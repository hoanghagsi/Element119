"""Shape of the ⁵⁰Ti excitation function (review problem P1): count test of ⁵⁰Ti+²⁴²Pu and the two sensitivity
variants that try to reproduce it.

Count test. Data (she_xs.csv): at E* = 41 MeV, 3n 3 events (0.32 pb) and 4n 2 events (0.22 pb), i.e. 108 fb per xn
event (PRC 112 014603); at E* = 36 MeV one 3n event (0.054 pb, 54 fb per event; PRC 113 014614). Conditional on the
total number n of xn events, N36 ~ Binomial(n, p) with p = r/(1+r), r = R·k41/k36 and R = σ(36)/σ(41) from the
model, so no absolute normalisation enters (δ_r, P0 and the capture scale cancel in R). R is drawn from the
leave-one-reaction-out posteriors (⁵⁰Ti+²⁴²Pu removed; `calibrate --loo --save-loo-post`, loo_post/), mixed with the
full-calibration evidence weights, with an independent point scatter N(0, σ_pt²) at each of the two energies.
p_value = P(N36 ≤ 1 | n) averaged over the predictive of R.

Sensitivity variants (not production):
  pcnprior_v2_xb            calibrate --xb: barrier of f(E*) shifted by xb·(x_m − 0.78)/0.01 MeV
  results/physics/estar_offset_profile.csv   profile likelihood of a global E* offset of W_xn (stored result)

Run:  python -m shesim.ti_shape pcnprior_v2_loopost pcnprior_v2_xb        (needs loo_post/ of both variants)
Out:  results/calib/<variant>/ti242_shape_test.csv; paper_values() gives the macros for the papers.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binom

from . import calibrate as c
from . import nuclear_data as nd

RX = "50Ti+242Pu"
ECM = {36: 219.8, 41: 224.8}                       # c.m. energies of the two measurements (energy rule, fit_points)
K41_SUM, K41_3N, K36 = 540.0 / 5, 320.0 / 3, 54.0   # fb per event
N_SUM, N_3N = 6, 4                                  # xn events at both energies (sum of channels; 3n)


def count_test(variant, nsamp=3000, seed=5):
    from . import predict as P
    out = c.CAL / variant
    st = json.loads((out / "settings.json").read_text())
    c.set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False), st.get("poisson", 0), st.get("eplace", "v1"))
    evaps = st.get("evaps", ["WE"])
    emu = c.Emulator()
    hemu = c.HFEmulator() if c.needs_hf(evaps) else None
    cap, scr, pts, lim = c.common_points(emu, c.load_data(False), hemu=hemu, evaps=evaps)
    data = (cap, scr, pts[pts.reaction != RX], lim[lim.reaction != RX])     # predictive: R's own data not used
    ecm = dict(ECM)
    if c.CFG.get("eplace", "v1") != "v1":                  # data placed with the authors' Q (combine_xs.auth_dq)
        p_ = pts[pts.reaction == RX]
        ecm = {36: float(p_.Ecm.min()), 41: float(p_.Ecm.max())}
        print(f"{RX}: E_cm of the two measurements {ecm}", flush=True)
    ev = pd.read_csv(out / "evidence.csv")
    if "evap" not in ev:
        ev["evap"] = "WE"
    rng = np.random.default_rng(seed)
    rows = []
    for evap, g in ev.groupby("evap"):
        draws = []
        for _, e in g.iterrows():
            n = int(round(nsamp * e.weight / g.weight.sum()))
            if n == 0:
                continue
            post = np.load(out / "loo_post" / f"posterior_{c.model_tag(e.trend, e['var'], e.set, e.evap)}__LOO_{RX}.npy")
            draws.append((e.trend, e["var"], e.set, e.evap, post[rng.integers(0, len(post), n)], e.weight / n))
        S, lw, _, _ = P.sigma_draws(RX, emu, data, draws, rng, np.array([ecm[36], ecm[41]]), hemu=hemu)
        w = np.exp(lw - lw.max())
        spt = np.concatenate([d[4][:, 6] for d in draws])
        tot = sum(S[x] for x in S)
        for lab, s, k41, n in (("sum xn", tot, K41_SUM, N_SUM), ("3n", S[3], K41_3N, N_3N)):
            lr = np.log10(s[:, 0] / s[:, 1]) + rng.normal(0, 1, len(w)) * np.sqrt(2) * spt
            r = 10 ** lr * k41 / K36
            pv = np.average(binom.cdf(1, n, r / (1 + r)), weights=w)
            q = P.wquant(lr, w, np.array([0.025, 0.16, 0.5, 0.84, 0.975]))
            Robs = 1 / (n - 1) * K36 / k41
            rows.append(dict(variant=variant, evap=evap, channel=lab, R_med=10 ** q[2], R16=10 ** q[1], R84=10 ** q[3],
                             R2p5=10 ** q[0], R97p5=10 ** q[4], R_obs=Robs, p_value=pv,
                             P_R_below_obs=float(np.average(lr < np.log10(Robs), weights=w))))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "ti242_shape_test.csv", index=False, float_format="%.5g")
    return d


def _bma_xb(variant):
    """Evidence-weighted posterior quantiles of xb (MeV per 0.01 of x_m)."""
    d = c.CAL / variant
    ev = pd.read_csv(d / "evidence.csv")
    saved = dict(c.CFG)
    c.CFG["xb"] = True                                  # parameter names of the xb fits; restored below
    xs, ws = [], []
    for r in ev.itertuples():
        p = np.load(d / f"posterior_{c.model_tag(r.trend, r.var, r.set, r.evap)}.npy")
        xs.append(p[:, c.pnames(r.trend, r.evap).index("xb")])
        ws.append(np.full(len(p), r.weight / len(p)))
    c.CFG.clear()
    c.CFG.update(saved)
    x, w = np.concatenate(xs), np.concatenate(ws)
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return {q: float(x[o][np.searchsorted(cw, q)]) for q in (0.16, 0.5, 0.84)}, float(w[x > 0].sum() / w.sum())


def paper_values(base="pcnprior_v2", loo="pcnprior_v2_loopost", xb="pcnprior_v2_xb"):
    """Macros for the papers (missing inputs give 'n/a')."""
    V = {}
    keys = ("TiShapeN TiShapeRobs TiShapeR TiShapeRlo TiShapeRhi TiShapeP TiShapePthree TiShapePhf TiShapePxb "
            "XbDLnZ XbMed XbLo XbHi XbPpos XbShiftBk XbShiftBkLo XbShiftBkHi XbSigThree XbEstarThree "
            "XbSigFortyOne ProdSigFortyOne XbPoneOpt XbPoneFortyOne XbDaysOpt XbInSampleRatio ProdInSampleRatio "
            "EoffPeak EoffPeakBf EoffDllTwo EoffDllTwoBf EoffRatioTwo EoffRatioZero").split()
    V.update({k: "n/a" for k in keys})
    try:
        t = pd.read_csv(c.CAL / loo / "ti242_shape_test.csv").set_index(["evap", "channel"])
        r = t.loc[("WE", "sum xn")]
        V.update(TiShapeN=str(N_SUM), TiShapeRobs=f"{r.R_obs:.2f}", TiShapeR=f"{r.R_med:.1f}",
                 TiShapeRlo=f"{r.R16:.1f}", TiShapeRhi=f"{r.R84:.1f}", TiShapeP=f"{r.p_value:.3f}",
                 TiShapePthree=f"{t.loc[('WE', '3n')].p_value:.2f}")
        if ("HF", "sum xn") in t.index:
            V["TiShapePhf"] = f"{t.loc[('HF', 'sum xn')].p_value:.3f}"
        tx = pd.read_csv(c.CAL / xb / "ti242_shape_test.csv").set_index(["evap", "channel"])
        V["TiShapePxb"] = f"{tx.loc[('WE', 'sum xn')].p_value:.2f}"
    except (FileNotFoundError, KeyError):
        pass
    try:
        a = pd.read_csv(c.CAL / base / "evidence.csv")
        a = a[a.evap == "WE"]
        b = pd.read_csv(c.CAL / xb / "evidence.csv")
        lm = lambda z: logsumexp(z) - np.log(len(z))                    # noqa: E731
        V["XbDLnZ"] = f"{lm(b.logz.values) - lm(a.logz.values):+.2f}"
        q, ppos = _bma_xb(xb)
        V.update(XbMed=f"{q[0.5]:.1f}", XbLo=f"{q[0.16]:.1f}", XbHi=f"{q[0.84]:.1f}", XbPpos=f"{ppos:.2f}")
        scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
        f = (scr.loc["50Ti+249Bk", "x_m"] - c.XB_REF) / 0.01
        V.update(XbShiftBk=f"{q[0.5] * f:.0f}", XbShiftBkLo=f"{q[0.16] * f:.0f}", XbShiftBkHi=f"{q[0.84] * f:.0f}")
        for v, pre in ((xb, "Xb"), (base, "Prod")):
            p = pd.read_csv(c.CAL / v / "predictions.csv", dtype={"xn": str})
            p = p[(p.reaction == "50Ti+249Bk") & (p.models == "all") & (p.xn == "3")].sort_values("Estar_mid")
            j = int((p.Estar_mid - 41).abs().values.argmin())
            V[f"{pre}SigFortyOne"] = f"{p.med.values[j]:.1f}"
            if pre == "Xb":
                i = int(p.med.values.argmax())
                V.update(XbSigThree=f"{p.med.values[i]:.1f}", XbEstarThree=f"{p.Estar_mid.values[i]:.0f}")
        ds = pd.read_csv(c.CAL / xb / "design_summary.csv")
        r = ds[(ds.reaction == "50Ti+249Bk") & (ds.facility == "DGFRS-2")].iloc[0]
        V.update(XbPoneOpt=f"{r.P1:.2f}", XbPoneFortyOne=f"{r.Eref_P1:.2f}", XbDaysOpt=f"{r.days_P50:.0f}")
        for v, pre in ((xb, "Xb"), (base, "Prod")):
            fp = pd.read_csv(c.CAL / v / "fit_points.csv")
            ev = pd.read_csv(c.CAL / v / "evidence.csv")
            ev = ev[ev.evap == "WE"].copy()
            ev["w"] = np.exp(ev.logz - ev.logz.max())
            fp = fp[(fp.evap == "WE") & (fp.reaction == RX) & (fp.xn == 3)].merge(ev[["trend", "var", "set", "w"]],
                                                                               on=["trend", "var", "set"])
            m = fp.groupby("Ecm").apply(lambda t: np.average(t.fit_med, weights=t.w), include_groups=False)
            V[f"{pre}InSampleRatio"] = f"{10 ** (m.loc[ECM[36]] - m.loc[ECM[41]]):.1f}"
    except (FileNotFoundError, KeyError, IndexError):
        pass
    V.update({k: "n/a" for k in ("PoisNpts PoisNone PoisFitRms PoisSigThree PoisSigFortyOne PoisPoneFortyOne "
                                 "TiShapePpois PoisLooChi PoisLooP").split()})
    try:                                            # Poisson likelihood for points with ≤ 3 events (calibrate --poisson 3)
        pv = base + "_pois3"
        fits = {}
        for v in (base, pv):
            f = pd.read_csv(c.CAL / v / "fit_points.csv")
            ev = pd.read_csv(c.CAL / v / "evidence.csv")
            ev = ev[ev.evap == "WE"].copy()
            ev["w"] = np.exp(ev.logz - ev.logz.max())
            f = f[f.evap == "WE"].merge(ev[["trend", "var", "set", "w"]], on=["trend", "var", "set"])
            fits[v] = f.groupby(["reaction", "xn", "Ecm", "sigma_pb"]).apply(
                lambda t: np.average(t.fit_med, weights=t.w), include_groups=False)
        pts_ = fits[base].reset_index()[["reaction", "xn", "sigma_pb"]]
        ne = c._event_counts(pts_)
        V.update(PoisNpts=str(int(np.sum(ne <= 3))), PoisNone=str(int(np.sum(ne == 1))),
                 PoisFitRms=f"{np.sqrt(np.mean((fits[pv] - fits[base]) ** 2)):.2f}")
        p = pd.read_csv(c.CAL / pv / "predictions.csv", dtype={"xn": str})
        p = p[(p.reaction == "50Ti+249Bk") & (p.models == "all") & (p.xn == "3")].sort_values("Estar_mid")
        j = int((p.Estar_mid - 41).abs().values.argmin())
        V.update(PoisSigThree=f"{p.med.max():.0f}", PoisSigFortyOne=f"{p.med.values[j]:.1f}")
        ds = pd.read_csv(c.CAL / pv / "design_summary.csv")
        V["PoisPoneFortyOne"] = f"{ds[(ds.reaction == '50Ti+249Bk') & (ds.facility == 'DGFRS-2')].iloc[0].Eref_P1:.2f}"
        t = pd.read_csv(c.CAL / pv / "ti242_shape_test.csv").set_index(["evap", "channel"])
        V["TiShapePpois"] = f"{t.loc[('WE', 'sum xn')].p_value:.3f}"
        sj = json.loads((c.CAL / pv / "loo_reaction_summary.json").read_text())["w_full"]
        V.update(PoisLooChi=f"{sj['chi2_z_1_1']:.1f}", PoisLooP=f"{sj['p_chi2_1_1']:.2f}")
    except (FileNotFoundError, KeyError, IndexError):
        pass
    try:
        e = pd.read_csv(nd.ROOT / "results" / "physics" / "estar_offset_profile.csv")
        for tr, key in (("pcnZ", "EoffDllTwo"), ("bfZ", "EoffDllTwoBf")):
            g = e[e.trend == tr].set_index("dE")
            V[key] = f"{g.loc[-2.0, 'maxll'] - g.maxll.max():.0f}"
        g = e[(e.trend == "pcnZ")].set_index("dE")
        gb = e[(e.trend == "bfZ")].set_index("dE")
        sg = lambda x: "0" if x == 0 else f"{x:+.0f}"                      # noqa: E731
        V.update(EoffPeak=sg(g.maxll.idxmax()), EoffPeakBf=sg(gb.maxll.idxmax()),
                 EoffRatioTwo=f"{g.loc[-2.0, 'ratio_Ti242_36_41']:.1f}", EoffRatioZero=f"{g.loc[0.0, 'ratio_Ti242_36_41']:.1f}")
    except (FileNotFoundError, KeyError):
        pass
    return V


def fig(base="pcnprior_v2", xb="pcnprior_v2_xb", loo="pcnprior_v2_loopost"):
    """(a) ⁵⁰Ti+²⁴²Pu, sum of xn channels: production and xb (target-averaged, in-sample) with the two measurements;
    (b) ⁵⁰Ti+²⁴⁹Bk 3n: production and xb, E* ≈ 41 MeV marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plot_calibration import GRID, S, TXT, TXT2, style        # noqa: F401
    V = paper_values(base, loo, xb)
    fig_, axs = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=150)
    for ax, rx, xn, title in ((axs[0], RX, "sum", "(a) ⁵⁰Ti+²⁴²Pu, sum of xn channels"),
                              (axs[1], "50Ti+249Bk", "3", "(b) ⁵⁰Ti+²⁴⁹Bk, 3n")):
        style(ax)
        for v, col, ls, lab in ((base, S[0], "-", "production (α+β)"), (xb, S[1], (0, (5, 2)), "fissility-dependent barrier (xb)")):
            p = pd.read_csv(c.CAL / v / "predictions.csv", dtype={"xn": str})
            p = p[(p.reaction == rx) & (p.models == "all") & (p.xn == xn)].sort_values("Estar_mid")
            ax.fill_between(p.Estar_mid, p.p16, p.p84, color=col, alpha=0.14, lw=0)
            ax.plot(p.Estar_mid, p.med, color=col, lw=2.0, ls=ls, label=lab)
        ax.set_yscale("log")
        ax.set_xlim(28, 50)
        ax.set_xlabel("E* at mid-target (MeV)", color=TXT2, fontsize=9)
        ax.set_title(title, fontsize=10, color=TXT, loc="left")
    ax = axs[0]
    E = np.array([41.0, 36.0])
    y = np.array([540.0, 54.0])                                     # fb; 36 MeV: one 3n event (Gehrels 68 %)
    lo, hi = np.array([233.0, 45.0]), np.array([365.0, 124.0])       # Gehrels 68 % for 5 and 1 events
    ax.errorbar(E, y, yerr=[lo, hi], fmt="o", ms=7, mfc=TXT, mec="white", mew=1.5, ecolor=TXT, elinewidth=1.4,
                capsize=0, label="DGFRS-2 (2025, 2026)", zorder=5)
    ax.annotate("5 events", (41, 540), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TXT)
    ax.annotate("1 event", (36, 54), xytext=(6, -12), textcoords="offset points", fontsize=8, color=TXT)
    ax.text(0.03, 0.97, f"count test, leave-reaction-out:\nP(≤1 event at 36 MeV) = {V['TiShapeP']} (production), "
            f"{V['TiShapePxb']} (xb)", transform=ax.transAxes, fontsize=7.8, color=TXT2, va="top")
    ax.set_ylabel("σ (fb)", color=TXT2, fontsize=9)
    ax.set_ylim(8, 5e3)
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")
    ax = axs[1]
    ax.axvline(41, color=TXT2, lw=0.9, ls=(0, (2, 3)))
    ax.annotate(f"E* ≈ 41 MeV: {V['ProdSigFortyOne']} / {V['XbSigFortyOne']} fb", (41, 1.2), xytext=(4, 0),
                textcoords="offset points", fontsize=7.8, color=TXT2)
    ax.set_ylim(0.8, 60)
    ax.set_ylabel("σ (fb)", color=TXT2, fontsize=9)
    fig_.tight_layout()
    for ext in ("png", "pdf"):
        fig_.savefig(c.CAL / xb / f"fig_ti_shape.{ext}")
    print("→", c.CAL / xb / "fig_ti_shape.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--fig"]:
        fig()
    else:
        for v in sys.argv[1:]:
            print(count_test(v).round(4).to_string(index=False))
