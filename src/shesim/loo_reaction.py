"""Reaction-level calibration of the leave-one-reaction-out (LOO) predictions: is the between-reaction scatter τ of
the random effect δ_r large enough for a new reaction?

The point-level LOO coverage (calibrate.py, loo_summary.csv; prereg.loo_bma) treats the points of a left-out reaction
one by one, although they share δ_r and the fitted parameters. Here the points of a reaction are tested jointly.
For every model m and left-out reaction R, posterior draws v of the fit without R give the residuals
r_i = y_i − μ_i(v) of R's points, and the joint LOO predictive density of R's data is the compound-symmetric normal

    y_R | v ~ N(μ(v), k²τ² 11ᵀ + diag(s_i² + (c·σ_pt)²)),

with s_i the data + emulator error. k = c = 1 is the model as fitted; k > 1 inflates the scatter between reactions,
c > 1 the scatter of points about their reaction's curve. The model average is the mixture over draws and models with
the evidence weights of the full calibration (as prereg.loo_bma) or of the LOO fits (logz_loo). The log score
L(k, c) = Σ_R log p(y_R | k, c) is maximized on a grid; 2ΔL against k = c = 1 is a likelihood-ratio statistic with
two degrees of freedom. Diagnostics per reaction: the PIT of the precision-weighted mean residual
r̄ = Σ w_i r_i / Σ w_i under N(0, k²τ² + 1/Σ w_i), and its normal score z_R; Σ z_R² ~ χ²(n_R) if the model is calibrated.

Per reaction, only models that use all of its points enter the mixture (a joint density needs the same data).
The posteriors of the LOO fits come from `calibrate --loo --save-loo-post` (loo_post/). The point-level coverage
at (k, c) is recomputed from the same draws, so that the effect of an inflation on the per-point intervals is visible.

Run:  python -m shesim.loo_reaction --variant pcnprior_v2_loopost [-n 1000] [-j 40]
Out:  results/calib/<variant>/{loo_reaction.csv, loo_reaction_grid.csv, loo_reaction_points.csv,
      loo_reaction_summary.json, fig_loo_reaction.png/.pdf}
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2, norm

from .calibrate import CAL, Emulator, HFEmulator, Problem, common_points, load_data, model_tag, needs_hf, set_config

KGRID = np.round(np.arange(0.6, 3.01, 0.05), 3)
CGRID = np.round(np.arange(0.4, 2.01, 0.1), 3)
_G = {}


def _init(variant):
    out = CAL / variant
    st = json.loads((out / "settings.json").read_text())
    set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False), st.get("poisson", 0), st.get("eplace", "v1"))
    evaps = st.get("evaps", ["WE"])
    _G["emu"] = Emulator()
    _G["hemu"] = HFEmulator() if needs_hf(evaps) else None
    _G["data"] = common_points(_G["emu"], load_data(st.get("prelim", False)), hemu=_G["hemu"], evaps=evaps)
    _G["pcn_prior"] = st.get("pcn_prior", True)
    _G["out"] = out


def residual_task(job):
    """Residuals of reaction rx's points for nd_ draws of the posterior fitted without rx."""
    trend, var, st, evap, rx, nd_, seed = job
    f = _G["out"] / "loo_post" / f"posterior_{model_tag(trend, var, st, evap)}__LOO_{rx}.npy"
    if not f.exists():
        return None
    cap, scr, pts, lim = _G["data"]
    prob = Problem(_G["emu"], cap, scr, pts[pts.reaction == rx], lim.iloc[0:0], var, st, _G["pcn_prior"],
                   trend=trend, evap=evap, hemu=_G["hemu"])
    if len(prob.pts) == 0:
        return None
    post = np.load(f)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(post), min(nd_, len(post)), replace=False)
    R, T, S = [], [], []
    for v in post[idx]:
        P = prob.phis(v)
        if P is None:                                   # extrapolated barrier shift outside the design box
            continue
        R.append(prob.y - prob.mu_points(v, P))
        T.append(v[5])
        S.append(v[6])
    if len(R) < 50:
        return None
    return dict(trend=trend, var=var, set=st, evap=evap, reaction=rx, r=np.array(R), tau=np.array(T),
                spt=np.array(S), s2=prob.s2.copy(), y=prob.y.copy(),
                pts=prob.pts[["reaction", "xn", "Ecm", "sigma_pb"]].reset_index(drop=True))


def joint_logpdf(r, tau, spt, s2, k, c):
    """log N(r; 0, k²τ² 11ᵀ + diag(s2 + c²σ_pt²)) per draw: r (nd, n), tau, spt (nd,), s2 (n,)."""
    t2 = (k * tau) ** 2
    v = s2[None, :] + (c * spt[:, None]) ** 2
    w = 1.0 / v
    sw = w.sum(1)
    swr = (w * r).sum(1)
    p = 1.0 / t2 + sw
    return (-0.5 * ((w * r * r).sum(1) - swr ** 2 / p) - 0.5 * np.log(2 * np.pi * v).sum(1)
            - 0.5 * np.log(t2 * p))


def rbar_pit(r, tau, spt, s2, k, c):
    """Per draw: Φ of the precision-weighted mean residual under N(0, k²τ² + 1/Σw)."""
    w = 1.0 / (s2[None, :] + (c * spt[:, None]) ** 2)
    rb = (w * r).sum(1) / w.sum(1)
    return norm.cdf(rb / np.sqrt((k * tau) ** 2 + 1.0 / w.sum(1))), rb


def point_pit(r, tau, spt, s2, k, c):
    """Per draw and point: Φ of the residual under its marginal N(0, k²τ² + s² + c²σ_pt²)."""
    return norm.cdf(r / np.sqrt((k * tau[:, None]) ** 2 + s2[None, :] + (c * spt[:, None]) ** 2))


def logscore(res, wcol, k, c):
    """Σ_R log p(y_R | k, c) of the model mixture with weights from column wcol."""
    tot = 0.0
    for rx, g in res.groupby("reaction"):
        w = g[wcol].values / g[wcol].sum()
        lp = [logsumexp(joint_logpdf(e.r, e.tau, e.spt, e.s2, k, c)) - np.log(len(e.tau)) for e in g.itertuples()]
        tot += float(logsumexp(np.array(lp), b=w))
    return tot


def summarise(res, wcol, k, c):
    """Mixture statistics per reaction and per point at (k, c) with model weights from column wcol."""
    rows, prow = [], []
    for rx, g in res.groupby("reaction"):
        w = g[wcol].values / g[wcol].sum()
        lp = [logsumexp(joint_logpdf(e.r, e.tau, e.spt, e.s2, k, c)) - np.log(len(e.tau)) for _, e in g.iterrows()]
        pits, rbs = zip(*[rbar_pit(e.r, e.tau, e.spt, e.s2, k, c) for _, e in g.iterrows()])
        pit = float(sum(wi * p.mean() for wi, p in zip(w, pits)))
        rb = float(sum(wi * b.mean() for wi, b in zip(w, rbs)))
        # variance budget of the predicted reaction mean: random effect, parameters (spread of r̄ over the draws and
        # models of the mixture) and data (1/Σw)
        v_tau = float(sum(wi * np.mean((k * e.tau) ** 2) for wi, (_, e) in zip(w, g.iterrows())))
        v_par = float(sum(wi * np.mean((b - rb) ** 2) for wi, b in zip(w, rbs)))
        v_dat = float(sum(wi * np.mean(1.0 / (1.0 / (e.s2[None, :] + (c * e.spt[:, None]) ** 2)).sum(1))
                          for wi, (_, e) in zip(w, g.iterrows())))
        rows.append(dict(reaction=rx, n=len(g.y.iloc[0]), logp=float(logsumexp(np.array(lp), b=w)), rbar=rb,
                         pit=pit, z=float(norm.ppf(np.clip(pit, 1e-6, 1 - 1e-6))), sd_tau=np.sqrt(v_tau),
                         sd_par=np.sqrt(v_par), sd_dat=np.sqrt(v_dat), sd_tot=np.sqrt(v_tau + v_par + v_dat)))
        pp = sum(wi * point_pit(e.r, e.tau, e.spt, e.s2, k, c).mean(0) for wi, (_, e) in zip(w, g.iterrows()))
        prow.append(g.pts.iloc[0].assign(y=g.y.iloc[0], pit=pp))
    return pd.DataFrame(rows), pd.concat(prow, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior_v2_loopost")
    ap.add_argument("-n", type=int, default=1000, help="posterior draws per LOO fit")
    ap.add_argument("-j", type=int, default=20)
    ap.add_argument("--fig-only", action="store_true", help="redraw the figure from the stored CSV/JSON files")
    args = ap.parse_args()
    out = CAL / args.variant
    if args.fig_only:
        fig(out, json.loads((out / "loo_reaction_summary.json").read_text())["w_full"])
        return
    ev = pd.read_csv(out / "evidence.csv")
    if "evap" not in ev:
        ev["evap"] = "WE"
    lo = pd.read_csv(out / "loo.csv")
    rxs = sorted(lo.left_out.unique())
    jobs = [(e.trend, e["var"], e.set, e.evap, rx, args.n, 1000 + i) for i, (_, e) in enumerate(ev.iterrows())
            for rx in rxs]
    with Pool(args.j, initializer=_init, initargs=(args.variant,)) as pool:
        res = [r for r in pool.map(residual_task, jobs, chunksize=1) if r is not None]
    res = pd.DataFrame(res)
    key = ["trend", "var", "set", "evap"]
    res = res.merge(ev[key + ["weight"]], on=key)
    lz = lo.groupby(key + ["left_out"]).logz_loo.first().rename("logz_loo").reset_index()
    res = res.merge(lz.rename(columns={"left_out": "reaction"}), on=key + ["reaction"], how="left")
    # a joint density needs the same points in every model: keep, per reaction, the models that use all of its points
    res["npt"] = [len(y) for y in res.y]
    ndrop = int((res.npt < res.groupby("reaction").npt.transform("max")).sum())
    res = res[res.npt == res.groupby("reaction").npt.transform("max")].reset_index(drop=True)
    print(f"{ndrop} LOO fits dropped because their set does not cover every point of the left-out reaction")
    res["w_loo"] = res.groupby("reaction").logz_loo.transform(lambda z: np.exp(z - z.max()))
    res["w_full"] = res.weight
    print(f"{len(res)} LOO fits with residuals, {res.reaction.nunique()} reactions")

    summ = {}
    grids = []
    for wcol in ("w_full", "w_loo"):
        G = np.array([[logscore(res, wcol, k, c) for c in CGRID] for k in KGRID])
        i1, j1 = int(np.argmin(np.abs(KGRID - 1))), int(np.argmin(np.abs(CGRID - 1)))
        ik, jc = np.unravel_index(np.argmax(G), G.shape)
        kc1 = int(np.argmax(G[:, j1]))                    # best k with c = 1
        grids.append(pd.DataFrame([dict(weights=wcol, k=k, c=c, logscore=G[a, b]) for a, k in enumerate(KGRID)
                                   for b, c in enumerate(CGRID)]))
        # profile 68/95 % ranges of k at c = 1 (likelihood ratio, one parameter)
        prof = G[:, j1]
        if not np.all(np.isfinite(prof)):
            print(f"warning: {wcol}: {int(np.sum(~np.isfinite(prof)))} non-finite log scores on the k grid (c = 1)")
        rng68 = KGRID[prof >= np.nanmax(prof) - 0.5]
        rng95 = KGRID[prof >= np.nanmax(prof) - 1.92]
        if len(rng68) == 0 or len(rng95) == 0:
            rng68 = rng95 = np.array([np.nan])
        s = dict(L_1_1=float(G[i1, j1]), k_best=float(KGRID[ik]), c_best=float(CGRID[jc]), L_best=float(G[ik, jc]),
                 LR_2dof=float(2 * (G[ik, jc] - G[i1, j1])),
                 p_2dof=float(chi2.sf(2 * (G[ik, jc] - G[i1, j1]), 2)),
                 k_best_c1=float(KGRID[kc1]), L_best_c1=float(G[kc1, j1]), LR_k=float(2 * (G[kc1, j1] - G[i1, j1])),
                 p_k=float(chi2.sf(2 * (G[kc1, j1] - G[i1, j1]), 1)),
                 k68=[float(rng68.min()), float(rng68.max())], k95=[float(rng95.min()), float(rng95.max())])
        for lab, (k, c) in {"1_1": (1.0, 1.0), "kbest_c1": (KGRID[kc1], 1.0),
                            "kbest_cbest": (KGRID[ik], CGRID[jc])}.items():
            rr, pp = summarise(res, wcol, k, c)
            s[f"chi2_z_{lab}"] = float((rr.z ** 2).sum())
            s[f"p_chi2_{lab}"] = float(chi2.sf((rr.z ** 2).sum(), len(rr)))
            s[f"in68_rx_{lab}"] = float(((rr.pit > 0.16) & (rr.pit < 0.84)).mean())
            s[f"in68_pt_{lab}"] = float(((pp.pit > 0.16) & (pp.pit < 0.84)).mean())
            s[f"in95_pt_{lab}"] = float(((pp.pit > 0.025) & (pp.pit < 0.975)).mean())
            s[f"rms_rbar_{lab}"] = float(np.sqrt((rr.rbar ** 2).mean()))
            for comp in ("tau", "par", "dat", "tot"):
                s[f"rms_sd_{comp}_{lab}"] = float(np.sqrt((rr[f"sd_{comp}"] ** 2).mean()))
            if wcol == "w_full":
                rr.assign(k=k, c=c).to_csv(out / f"loo_reaction_{lab}.csv", index=False, float_format="%.4g")
                pp.assign(k=k, c=c).to_csv(out / f"loo_reaction_points_{lab}.csv", index=False, float_format="%.4g")
        s["n_rx"] = int(res.reaction.nunique())
        summ[wcol] = s
        print(wcol, json.dumps(s, indent=1))
    pd.concat(grids).to_csv(out / "loo_reaction_grid.csv", index=False, float_format="%.5g")
    # τ of the leading models (posterior of the full fits) for reference
    taus = {}
    for _, e in ev.sort_values("weight", ascending=False).head(5).iterrows():
        p = np.load(out / f"posterior_{model_tag(e.trend, e['var'], e.set, e.evap)}.npy")
        taus[model_tag(e.trend, e["var"], e.set, e.evap)] = dict(weight=float(e.weight),
                                                                  tau=np.percentile(p[:, 5], [16, 50, 84]).tolist(),
                                                                  spt=np.percentile(p[:, 6], [16, 50, 84]).tolist())
    summ["tau_full_fits"] = taus
    (out / "loo_reaction_summary.json").write_text(json.dumps(summ, indent=1))
    fig(out, summ["w_full"])
    print("→", out)


def tex_rx(rx: str) -> str:
    """'48Ca+238U' -> '$^{48}$Ca\\,+\\,$^{238}$U' for the papers."""
    import re
    return "\\,+\\,".join(re.sub(r"^(\d+)([A-Za-z]+)$", r"$^{\1}$\2", x) for x in rx.split("+"))


def paper_values(variant: str = "pcnprior_v2") -> dict:
    """LaTeX values of the reaction-level test for the papers (shesim.paper_pipeline, shesim.prereg); {} if the test
    has not been run. The test lives in <variant>_loopost (same calibration with the LOO posteriors saved)."""
    out = CAL / f"{variant}_loopost"
    f = out / "loo_reaction_summary.json"
    if not f.exists():
        return {}
    s = json.loads(f.read_text())["w_full"]
    r = pd.read_csv(out / "loo_reaction_1_1.csv")
    far = r[r.z.abs() > 2]
    V = dict(TauRxN=int(s["n_rx"]), TauChi=f"{s['chi2_z_1_1']:.1f}", TauP=f"{s['p_chi2_1_1']:.2f}",
             TauKbest=f"{s['k_best_c1']:.1f}", TauKsix=f"{s['k68'][1]:.2g}", TauKnine=f"{s['k95'][1]:.3g}",
             TauLR=f"{s['LR_k']:.2f}", TauInSix=int(round(s['in68_rx_1_1'] * s['n_rx'])),
             TauFarN=len(far), TauFar=", ".join(tex_rx(x) for x in far.reaction),
             TauRbarRms=f"{np.sqrt((r.rbar ** 2).mean()):.2f}")
    if "sd_tot" in r:
        for comp in ("tau", "par", "dat", "tot"):
            V[f"TauSd{comp.capitalize()}"] = f"{np.sqrt((r[f'sd_{comp}'] ** 2).mean()):.2f}"
    # sensitivity variant with τ of a new reaction scaled by the upper end of the 95 % range (variants *_tau13, *_tau185)
    sv = CAL / f"{variant}_tau{str(round(s['k95'][1], 2)).replace('.', '')}"
    if (sv / "sheet_summary.csv").exists() and (sv / "design_summary.csv").exists():
        sh = pd.read_csv(sv / "sheet_summary.csv")
        q = sh[(sh.reaction == "50Ti+249Bk") & (sh.xn == "3n")].iloc[0]
        ds = pd.read_csv(sv / "design_summary.csv").set_index(["reaction", "facility"])
        f2 = lambda x: f"{x:.2g}" if x < 10 else f"{x:.0f}"                                   # noqa: E731
        V.update(TauSensSig=f2(q.sigma_med_fb), TauSensLo=f2(q.sigma_16), TauSensHi=f2(q.sigma_84),
                 TauSensPone=f"{ds.loc[('50Ti+249Bk', 'DGFRS-2')].P1:.2f}",
                 TauSensDays=f"{ds.loc[('50Ti+249Bk', 'DGFRS-2')].days_P50:.0f}")
        if ("54Cr+243Am", "SHANS2") in ds.index and "null_P1" in ds:
            V["TauSensCrNullPone"] = f"{ds.loc[('54Cr+243Am', 'SHANS2')].null_P1:.2f}"
    return V


def fig(out, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TXT2 = "#666666"
    a = pd.read_csv(out / "loo_reaction_1_1.csv")
    b = pd.read_csv(out / "loo_reaction_kbest_c1.csv")
    g = pd.read_csv(out / "loo_reaction_grid.csv")
    g = g[(g.weights == "w_full") & np.isclose(g.c, 1.0)]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=170, gridspec_kw=dict(width_ratios=[1.5, 1]))
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=TXT2)
    o = a.sort_values("rbar").reaction.tolist()
    a = a.set_index("reaction").loc[o]
    b = b.set_index("reaction").loc[o]
    y = np.arange(len(o))
    ax = axs[0]
    ax.axvspan(-1, 1, color="#e6e6e6", zorder=0, lw=0)
    ax.axvline(0, color=TXT2, lw=0.8)
    ax.plot(a.z, y + 0.12, "o", color="#257de0", ms=6, label="as fitted ($k=1$)")
    ax.plot(b.z, y - 0.12, "s", color="#f47230", ms=5.5, label=f"$\\tau$ scaled by $k={s['k_best_c1']:.2f}$")
    lab = [r.replace("48Ca", "$^{48}$Ca").replace("50Ti", "$^{50}$Ti").replace("54Cr", "$^{54}$Cr") for r in o]
    lab = [__import__("re").sub(r"\+(\d+)", r"+$^{\1}$", t) for t in lab]
    ax.set_yticks(y, lab, fontsize=8)
    ax.set_xlabel("normal score $z_R$ of the reaction's mean residual (leave-one-reaction-out)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title(f"(a) {s['n_rx']} reactions; $\\Sigma z_R^2$ = {s['chi2_z_1_1']:.1f} ($k=1$, p = {s['p_chi2_1_1']:.2f}), "
                 f"{s['chi2_z_kbest_c1']:.1f} ($k={s['k_best_c1']:.2f}$)", fontsize=9, loc="left")
    ax = axs[1]
    ax.plot(g.k, g.logscore - g.logscore.max(), color="#191919", lw=2)
    ax.axhline(-0.5, color=TXT2, lw=0.8, ls=":")
    ax.axhline(-1.92, color=TXT2, lw=0.8, ls="--")
    ax.axvline(1.0, color="#257de0", lw=1)
    ax.axvline(s["k_best_c1"], color="#f47230", lw=1)
    ax.set_ylim(-6, 0.5)
    ax.set_xlabel("scale $k$ of $\\tau$ in the LOO prediction", fontsize=9)
    ax.set_ylabel("$\\Delta$ log score $\\Sigma_R \\log p(y_R)$", fontsize=9)
    ax.set_title("(b) joint LOO log score; dotted, dashed: 68, 95 % range", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_loo_reaction.png")
    fig.savefig(out / "fig_loo_reaction.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
