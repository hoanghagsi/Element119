"""Figures for the Bayesian calibration (shesim.calibrate) and the candidate predictions (shesim.predict).

Out: results/calib/<variant>/fig_calibration.png, fig_candidates.png, fig_ranking.png;
     results/calib/fig_variants.png (all variants)
Run: python -m shesim.plot_calibration [--variant pcnprior]
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import nuclear_data as nd
from .combine_xs import data_ecm
from .calibrate import (CAL, Z0, Emulator, HFEmulator, Problem, common_points, load_data, model_tag, needs_hf,
                        pnames, set_config)

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BEAM_COL = {"48Ca": S[0], "50Ti": S[1], "54Cr": S[2], "51V": S[3], "58Fe": S[4], "64Ni": S[5]}
SETS = ["FRDM95+MN", "FRDM95+TF", "KTUY+K", "WS4+BFWS4"]
TREND_LAB = {"none": "no Z-trend", "pcnZ": "P⁰ Z-trend", "bfZ": "B_f Z-trend", "bfZN": "B_f Z+N trend"}
TREND_COL = {"none": "#9a9a9a", "pcnZ": S[0], "bfZ": S[1], "bfZN": S[2]}
MKEY = ["trend", "var", "set", "evap"]


def evidence(out):
    ev = pd.read_csv(out / "evidence.csv")
    if "evap" not in ev:
        ev["evap"] = "WE"
    return ev


def settings(out):
    st = json.loads((out / "settings.json").read_text())
    set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False), st.get("poisson", 0), st.get("eplace", "v1"))
    return st


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=8.5)
    ax.grid(True, color=GRID, lw=0.6)


def pretty(rx):
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    out = []
    for part in rx.split("+"):
        A, Z = nd.parse_nuclide(part)[::-1]
        out.append(str(A).translate(sup) + nd.symbol(Z) if Z < 119 else str(A).translate(sup) + str(Z))
    return "+".join(out)


def mixture_quantiles(meds, sds, w, qs=(0.025, 0.16, 0.5, 0.84, 0.975)):
    x = np.linspace(min(meds - 5 * sds), max(meds + 5 * sds), 2000)
    from scipy.stats import norm
    cdf = sum(wi * norm.cdf(x, m, s) for m, s, wi in zip(meds, sds, w)) / np.sum(w)
    return np.interp(qs, cdf, x)


def label(trend, var, st, evap="WE"):
    pot = "B0" if var.startswith("B0") else "AW"
    return f"{TREND_LAB[trend]} | {pot} | {st}" + ("" if evap == "WE" else f" | {evap}")


def fig_calibration(out):
    ev = evidence(out)
    stg = settings(out)
    w = ev.set_index(MKEY).weight
    fp = pd.read_csv(out / "fit_points.csv")
    if "evap" not in fp:
        fp["evap"] = "WE"
    scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.8), dpi=150)

    # (a) in-sample: observed vs model, best model
    ax = axs[0, 0]
    style(ax)
    best = ev.loc[ev.weight.idxmax()]
    d = fp[(fp.trend == best.trend) & (fp["var"] == best["var"]) & (fp.set == best.set) & (fp.evap == best.evap)]
    lim = (-2.6, 1.7)
    ax.fill_between(lim, np.array(lim) - np.log10(3), np.array(lim) + np.log10(3), color=TXT2, alpha=0.12, lw=0)
    ax.plot(lim, lim, color=TXT2, lw=1)
    for b, g in d.groupby(d.reaction.str.split("+").str[0]):
        ax.errorbar(g.y, g.fit_med, yerr=[g.fit_med - g.fit_16, g.fit_84 - g.fit_med], xerr=g.slog, fmt="o", ms=5,
                    color=BEAM_COL.get(b, TXT2), mec="white", mew=0.8, elinewidth=0.8, capsize=0, label=f"{b} beam")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("measured log₁₀ σ (pb)", color=TXT, fontsize=9)
    ax.set_ylabel("calibrated model log₁₀ σ (pb), median and 68 %", color=TXT, fontsize=9)
    frac3 = np.mean(np.abs(d.y - d.fit_med) < np.log10(3))
    ax.set_title(f"(a) In-sample fit, {len(d)} points / {d.reaction.nunique()} reactions; best model\n"
                 f"     ({label(best.trend, best['var'], best.set, best.evap)}); grey: within ×3 ({frac3:.0%})",
                 loc="left", fontsize=10, color=TXT)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", labelcolor=TXT)

    # (b) leave-one-reaction-out, Bayesian model average
    ax = axs[0, 1]
    style(ax)
    f = out / "loo.csv"
    if f.exists():
        lo = pd.read_csv(f)
        if "evap" not in lo:
            lo["evap"] = "WE"
        lo["w"] = [w.get(k, 0.0) for k in zip(lo.trend, lo["var"], lo.set, lo.evap)]
        rows = []
        for rx, g in lo.groupby("left_out"):
            per = g.groupby(MKEY).agg(med=("pred_med", "mean"), y=("y", "mean"),
                                                         s=("pred_84", "mean"), s0=("pred_16", "mean"),
                                                         w=("w", "first"))
            sd = (per.s - per.s0) / 2
            q = mixture_quantiles((per.med - per.y).values, sd.values, per.w.values + 1e-12)
            rows.append(dict(rx=rx, Z=scr.loc[rx, "Z_CN"], x_m=scr.loc[rx, "x_m"], q=q,
                             n=int(g.groupby(MKEY).size().iloc[0])))
        rows = sorted(rows, key=lambda r: (r["Z"], r["x_m"]))
        for i, r in enumerate(rows):
            q = -r["q"][::-1]                        # residual = measured − predicted
            col = BEAM_COL.get(r["rx"].split("+")[0], TXT2)
            ax.plot([q[0], q[4]], [i, i], color=col, lw=1.2, alpha=0.5)
            ax.plot([q[1], q[3]], [i, i], color=col, lw=3.5, solid_capstyle="round")
            ax.plot(q[2], i, "o", ms=5, color=col, mec="white", mew=0.8)
            ok = q[0] <= 0 <= q[4]
            ax.annotate(("" if ok else "✗ ") + f"{pretty(r['rx'])} (Z={r['Z']}, n={r['n']})", (3.1, i),
                        fontsize=7, color=TXT if ok else S[1], va="center")
        ax.axvline(0, color=TXT2, lw=1)
        ax.axvspan(-np.log10(3), np.log10(3), color=TXT2, alpha=0.1, lw=0)
        ax.set_yticks([])
        ax.set_xlim(-4, 6.4)
        ax.set_xlabel("measured − predicted log₁₀ σ (dex), reaction left out of the fit", color=TXT, fontsize=9)
        ax.set_title("(b) Leave-one-reaction-out (model average): median, 68 % (thick),\n"
                     "     95 % (thin) of the prediction error; shaded: within ×3", loc="left", fontsize=10,
                     color=TXT)

    # (c) evidence: summed per Z-trend family, then the leading models
    ax = axs[1, 0]
    style(ax)
    fam = ev.groupby("trend").weight.sum()
    top = ev.sort_values("weight", ascending=False).head(8).iloc[::-1]
    ax.barh(range(len(top)), top.weight, color=[TREND_COL[t] for t in top.trend], height=0.6)
    for i, (wt, lz) in enumerate(zip(top.weight, top.logz)):
        ax.annotate(f"{wt:.2f}  (ln Z = {lz:.1f})", (wt, i), xytext=(4, 0), textcoords="offset points",
                    fontsize=7.5, color=TXT, va="center")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([label(t, v, s, e) for t, v, s, e in zip(top.trend, top["var"], top.set, top.evap)],
                       fontsize=7.5, color=TXT)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"posterior model weight (Bayesian evidence, equal prior odds over {len(ev)} models)", color=TXT,
                  fontsize=9)
    parts = [f"{TREND_LAB[t]} {fam.get(t, 0):.3f}" for t in TREND_LAB if t in fam]
    txt = "summed weight:  " + "   ".join(parts[:2]) + ("\n     " + "   ".join(parts[2:]) if len(parts) > 2 else "")
    if ev.evap.nunique() > 1:
        txt += "\n     " + "   ".join(f"{e} {x:.3f}" for e, x in ev.groupby("evap").weight.sum().items())
    ax.set_title("(c) Leading models: Z-trend | CCFULL potential | mass + barrier set\n     " + txt,
                 loc="left", fontsize=10, color=TXT)

    # (d) implied P0 per reaction vs Z_CN, best pcnZ model, with the population trend and its extrapolation
    ax = axs[1, 1]
    style(ax)
    pz = ev[(ev.trend == "pcnZ") & ~ev.evap.str.endswith("+FBD")].sort_values("weight", ascending=False)  # α+β form
    if len(pz):
        m = pz.iloc[0]
        post = np.load(out / f"posterior_{model_tag('pcnZ', m['var'], m.set, m.evap)}.npy")
        IG = pnames("pcnZ", m.evap).index("g")
        evaps = stg.get("evaps", ["WE"])
        emu = Emulator()
        hemu = HFEmulator() if needs_hf(evaps) else None
        cap, sc_, pts, lim_ = common_points(emu, load_data(stg.get("prelim", False)), hemu=hemu, evaps=evaps)
        prob = Problem(emu, cap, sc_, pts, lim_.iloc[0:0], m["var"], m.set, trend="pcnZ", evap=m.evap, hemu=hemu)
        v = np.median(post, 0)
        P = prob.phis(v)
        imp = prob.y - (prob.mu_points(v, P) - v[3] - v[4] * prob.xm - prob.offset(v)[prob.ri])   # log10 P0 per point
        dd = pd.DataFrame(dict(rx=prob.pts.reaction, lp=imp, s=np.sqrt(prob.s2 + v[6] ** 2)))
        g = dd.groupby("rx").agg(lp=("lp", "mean"), s=("s", lambda s: np.sqrt(1 / np.sum(1 / s ** 2))))
        zz = np.linspace(111.5, 120.5, 50)
        for xm, ls, lab in ((0.785, "-", "population, x_m = 0.785 (⁴⁸Ca + actinide)"),
                            (0.84, (0, (4, 2)), "population, x_m = 0.84 (⁵⁰Ti/⁵¹V + actinide)")):
            lp = post[:, 3][:, None] + post[:, 4][:, None] * (xm - 0.80) + post[:, IG][:, None] * (zz[None] - Z0)
            ax.fill_between(zz, np.percentile(lp, 16, 0), np.percentile(lp, 84, 0), color=S[0], alpha=0.12, lw=0)
            ax.plot(zz, np.median(lp, 0), color=S[0], lw=1.8, ls=ls, label=lab)
        for rx, r in g.iterrows():
            b = rx.split("+")[0]
            ax.errorbar(sc_.loc[rx, "Z_CN"] + (0.12 if b != "48Ca" else 0), r.lp, yerr=r.s, fmt="o", ms=5.5,
                        color=BEAM_COL.get(b, TXT2), mec="white", mew=0.8, elinewidth=0.8, capsize=0)
        for b in sorted(set(g.index.str.split("+").str[0])):
            ax.plot([], [], "o", color=BEAM_COL.get(b, TXT2), label=f"implied, {b} beam")
        ax.axvspan(118.5, 120.6, color=S[3], alpha=0.10, lw=0)
        ax.annotate("extrapolation\n(Z = 119, 120)", (119.5, 1.9), fontsize=7.5, color=TXT2, ha="center", va="top")
        ax.set_xlim(111.5, 120.6)
        ax.set_ylim(-10, 2.2)
        ax.set_xlabel("Z of the compound nucleus", color=TXT, fontsize=9)
        ax.set_ylabel("log₁₀ P⁰ (effective normalisation)", color=TXT, fontsize=9)
        ax.set_title(f"(d) Z-trend of P⁰, best P⁰-trend model: g = {np.median(post[:, IG]):.2f} dex/Z, "
                     f"τ = {np.median(post[:, 5]):.2f} dex\n     points: implied by each reaction's data "
                     "(median θ)", loc="left", fontsize=10, color=TXT)
        ax.legend(fontsize=7, frameon=False, loc="lower left", labelcolor=TXT)
    fig.tight_layout()
    fig.savefig(out / "fig_calibration.png")
    plt.close(fig)


def limits_for(rx, xs, scr):
    """Published upper limits of reaction rx: list of (E* or None, σ_lim fb, preliminary)."""
    out = []
    l = xs[(xs.projectile + "+" + xs.target == rx) & (xs.upper_limit == 1)]
    for _, r in l.iterrows():
        At, Ap = nd.parse_nuclide(r.target)[1], nd.parse_nuclide(r.projectile)[1]
        e0, src = data_ecm(r.E_lab_MeV, r.Estar_mid, At / (At + Ap), scr.loc[rx, "Q_med"])
        Es = e0 + scr.loc[rx, "Q_med"] if src is not None else None
        out.append((Es, r.sigma_pb * 1e3, bool(r.preliminary)))
    return out


def fig_candidates(out, reactions):
    pr = pd.read_csv(out / "predictions.csv")
    if "models" in pr:
        pr = pr[pr.models == "all"]
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
    n = len(reactions)
    nc = 4
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.9 * nc, 3.3 * nr + 0.9), dpi=150, sharey=True, squeeze=False)
    for ax, rx in zip(axs.flat, reactions):
        style(ax)
        for x, col, ls in (("2", S[3], (0, (4, 2))), ("3", S[0], "-"), ("4", S[1], "-"), ("5", S[2], "-")):
            d = pr[(pr.reaction == rx) & (pr.xn == x)].sort_values("Estar_mid")
            ax.fill_between(d.Estar_mid, d.p16, d.p84, color=col, alpha=0.15, lw=0)
            ax.plot(d.Estar_mid, d.med, color=col, lw=1.8, ls=ls, label=f"{x}n")
        d = pr[(pr.reaction == rx) & (pr.xn == "sum")].sort_values("Estar_mid")
        ax.plot(d.Estar_mid, d.med, color=TXT2, lw=0.9, ls=(0, (1, 1.5)), label="sum 2n–5n")
        EB = scr.loc[rx, "B_Bass"] + scr.loc[rx, "Q_med"]
        ax.axvline(EB, color=TXT2, lw=0.8, ls=(0, (2, 3)))
        ax.annotate("Bass", (EB, 1.5e4), fontsize=6.5, color=TXT2, rotation=90, ha="right", va="top")
        for Es, sl, pre in limits_for(rx, xs, scr):
            lab = f"< {sl:.3g} fb" + (" prelim." if pre else "")
            if Es is None:                                   # energy not published: show as a level
                ax.axhline(sl, color=TXT2, lw=1.0, ls=(0, (6, 2, 1, 2)))
                ax.annotate(lab + " (E not publ.)", (53.5, sl), xytext=(0, 3), textcoords="offset points",
                            fontsize=6.5, color=TXT2, ha="right")
            else:
                ax.plot(Es, sl, marker="v", ms=7, mfc="white", mec=TXT, mew=1.4, ls="none")
                ax.annotate(lab, (Es, sl), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=TXT)
        ax.set_yscale("log")
        ax.set_ylim(0.01, 2e4)
        ax.set_xlim(26, 54)
        ax.set_title(f"{pretty(rx)} → {scr.loc[rx, 'CN']}*", fontsize=9.5, color=TXT, loc="left")
        ax.set_xlabel("E* at mid-target (MeV)", color=TXT2, fontsize=8)
        d = pr[(pr.reaction == rx) & (pr.xn == "3")].sort_values("Estar_mid")
        f = lambda e, d=d: np.interp(e, d.Estar_mid, d.E_entry)
        g = lambda e, d=d: np.interp(e, d.E_entry, d.Estar_mid)
        top = ax.secondary_xaxis("top", functions=(f, g))
        lo, hi = f(26.5), f(53.5)
        top.set_xticks(np.arange(np.ceil(lo / 10) * 10, hi, 10))
        top.tick_params(colors=TXT2, labelsize=7)
        top.set_xlabel("beam energy at the target entrance (MeV)", color=TXT2, fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel("σ_ER (fb)", color=TXT, fontsize=9)
    for ax in list(axs.flat)[n:]:
        ax.set_visible(False)
    axs.flat[0].legend(fontsize=7, frameon=False, loc="lower left", labelcolor=TXT, ncol=2)
    nmod = len(evidence(out))
    fig.suptitle(f"Calibrated excitation functions (median and 68 %), Bayesian model average over {nmod} models; target "
                 "0.5 mg/cm² actinide on 0.68 mg/cm² Ti.\n▽ published upper limits (for the sum of channels unless the paper gives one channel). 2n dashed: "
                 "2n data exist only at E* = 31–36 MeV, below that it is an extrapolation.", x=0.01, ha="left",
                 fontsize=10, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "fig_candidates.png")
    plt.close(fig)


def fig_ranking(out, reactions):
    rk = pd.read_csv(out / "ranking.csv")
    rk = rk[rk.reaction.isin(reactions) & rk.xn.isin(["3", "4"])]
    best = rk.loc[rk.groupby("reaction").sigma_med_fb.idxmax()].sort_values("sigma_med_fb")
    scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    fig, ax = plt.subplots(figsize=(10.5, 0.5 * len(best) + 1.8), dpi=150)
    style(ax)
    zc = {118: S[2], 119: S[0], 120: S[1]}
    for i, r in enumerate(best.itertuples()):
        col = zc.get(scr.loc[r.reaction, "Z_CN"], S[2])
        ax.plot([r.sigma_16 / 3, r.sigma_97p5], [i, i], color=col, lw=1.2, alpha=0.5)
        ax.plot([r.sigma_16, r.sigma_84], [i, i], color=col, lw=4, solid_capstyle="round")
        ax.plot(r.sigma_med_fb, i, "o", ms=6, color=col, mec="white", mew=0.8)
        for Es, sl, pre in limits_for(r.reaction, xs, scr):
            ax.plot(sl, i + 0.28, marker="v", ms=6, mfc="white" if pre else TXT2, mec=TXT, mew=1.0, ls="none")
        days = r.days_per_event_1pmuA
        ax.annotate(f"{r.xn}n at E_beam ≈ {r.E_entry:.0f} MeV (E* {r.Estar_mid:.0f});  "
                    f"{days:,.0f} days/event at 1 pµA", (max(r.sigma_97p5, 1), i), xytext=(8, 0),
                    textcoords="offset points", fontsize=7.5, color=TXT, va="center")
    ax.set_yticks(range(len(best)))
    ax.set_yticklabels([f"{pretty(r)} → {scr.loc[r, 'CN']}" for r in best.reaction], fontsize=8.5, color=TXT)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 3e5)
    ax.set_xlabel("maximum σ_ER of the better of 3n/4n (fb): median, 68 % (thick), 16 %/3 – 97.5 % (thin)",
                  color=TXT, fontsize=9)
    for Z, col in zc.items():
        ax.plot([], [], "o", color=col, label=f"Z = {Z}")
    ax.plot([], [], "v", mfc=TXT2, mec=TXT, ls="none", label="published limit")
    ax.plot([], [], "v", mfc="white", mec=TXT, ls="none", label="preliminary limit")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", labelcolor=TXT)
    ax.set_title("Candidate reactions for Z = 119/120 ranked by the calibrated prediction; beam time for "
                 "0.5 mg/cm², 60 % efficiency", loc="left", fontsize=10, color=TXT)
    fig.tight_layout()
    fig.savefig(out / "fig_ranking.png")
    plt.close(fig)


# at most len(S) = 6 variants; the first one present is the reference ("main") of the figure
VARIANTS = [("pcnprior_v2", "v2: WE + HF (main)"), ("pcnprior_v2_we", "v2 box (a_f/a_n ≤ 1.20), WE only"),
            ("pcnprior_v3_we", "v3 box (a_f/a_n ≤ 1.35, E_d ≤ 35), WE only"), ("pcnprior_qfix", "v1 box + Q fix"),
            ("pcnprior", "v1"), ("pcnprior_v2_fbd", "v2 with FBD fusion step (not in the average)")]
VCOL = {v: S[k] for k, (v, _) in enumerate(VARIANTS)}          # colour follows the variant, not its rank


def fig_variants(reactions):
    """Best channel of each candidate under the four calibration variants (sheet_summary.csv of each)."""
    have = [(v, lab) for v, lab in VARIANTS if (CAL / v / "sheet_summary.csv").exists()]
    sh = {v: pd.read_csv(CAL / v / "sheet_summary.csv").set_index(["reaction", "xn"]) for v, _ in have}
    main = sh[have[0][0]]
    scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    rows = []
    for rx in reactions:
        m = main.loc[rx]
        m = m[m.index.isin(["3n", "4n"])]
        xn = m.sigma_med_fb.idxmax()
        rows.append((scr.loc[rx, "Z_CN"], m.loc[xn, "sigma_med_fb"], rx, xn))
    rows.sort()
    fig, ax = plt.subplots(figsize=(11.5, 0.62 * len(rows) + 2.4), dpi=150)
    style(ax)
    off = np.linspace(-0.27, 0.27, len(have))
    for i, (Z, _, rx, xn) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f5f5f5", lw=0, zorder=0)
        for k, (v, _) in enumerate(have):
            r = sh[v].loc[(rx, xn)]
            c = VCOL[v]
            ax.plot([r.sigma_16, r.sigma_84], [i + off[k]] * 2, color=c, lw=3, solid_capstyle="round", zorder=2)
            ax.plot(r.sigma_med_fb, i + off[k], "o", ms=5.5, color=c, mec="white", mew=0.8, zorder=3)
        for Es, sl, pre in limits_for(rx, xs, scr):
            ax.plot(sl, i, marker="v", ms=7, mfc="white" if pre else TXT2, mec=TXT, mew=1.0, ls="none", zorder=4)
        r0 = main.loc[(rx, xn)]
        ax.annotate(f"{xn}, E_beam ≈ {r0.E_entry:.0f} MeV", (1.01, i), xycoords=("axes fraction", "data"),
                    fontsize=7.5, color=TXT2, va="center")
    ax.axvline(10, color=TXT2, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{pretty(rx)} → {scr.loc[rx, 'CN']}" for _, _, rx, _ in rows], fontsize=8.5, color=TXT)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 2e4)
    ax.set_xlabel("maximum σ_ER of the channel (fb): median and 68 % interval", color=TXT, fontsize=9)
    for v, lab in have:
        ax.plot([], [], "o-", color=VCOL[v], lw=3, label=lab)
    ax.plot([], [], "v", mfc=TXT2, mec=TXT, ls="none", label="published limit")
    ax.plot([], [], "v", mfc="white", mec=TXT, ls="none", label="preliminary limit")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3,
              labelcolor=TXT)
    ax.set_title("Sensitivity of the predictions to the calibration choices (best channel of the main variant; "
                 "beam energy at the target entrance)", loc="left", fontsize=10, color=TXT)
    fig.tight_layout()
    fig.savefig(CAL / "fig_variants.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior")
    ap.add_argument("--no-variants", action="store_true", help="skip the comparison of variants (fig_variants)")
    args = ap.parse_args()
    out = CAL / args.variant
    fig_calibration(out)
    rxs = [r for r in nd.CANDIDATES if r in set(pd.read_csv(out / "predictions.csv").reaction)]
    fig_candidates(out, rxs)
    fig_ranking(out, rxs)
    if not args.no_variants:
        fig_variants(rxs)
    print(out)


if __name__ == "__main__":
    main()
