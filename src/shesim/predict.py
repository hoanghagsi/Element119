"""Posterior-predictive excitation functions and ranking of candidate reactions from the Bayesian calibration.

For every reaction R and beam energy at the entrance of the target (0.68 mg/cm² Ti backing + AnO2 with
0.5 mg/cm² actinide, CATIMA slices), σ_xn(E) is averaged over the slices for each posterior sample:

  σ_xn = < σ_cap(E_cm) · W_xn(E*; θ) · f(E*; Δ) · 10^(α + β(x_m − 0.8) + δ_R) >_slices   (P0 uncapped, as in calibrate)

Models (Z-trend × CCFULL potential × mass/barrier set × evaporation model) are mixed with their evidence weights
(BMA). For the bfZ/bfZN models the extrapolated barrier shift is clipped to the emulator box; the fraction of
clipped draws is reported. The emulator box, Q source and evaporation models are those of the calibration
(settings.json; variants of the first calibration use emu v1 and the reaction_screen Q). δ_R ~ N(0, τ²) for a reaction without data;
if R has data in she_xs.csv (measured points or upper limits, e.g. the TASCA limit for ⁵⁰Ti+²⁴⁹Bk), each draw
is weighted by the likelihood of those data (importance sampling), i.e. the prediction is conditioned on them.

Run:  python -m shesim.predict [--variant pcnprior] [--reactions ...]
Out:  results/calib/<variant>/predictions.csv, ranking.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from . import nuclear_data as nd
from .calibrate import (BF_TRENDS, BOX, CAL, E_TILT, ID, IE, N0, XB_REF, Z0, Emulator, HFEmulator, Problem, common_points,
                        evap_base, features, is_fbd, load_data, model_tag, needs_hf, pnames, qcol, scale,
                        set_config)
from . import pcn_fbd
from .combine_xs import interp_cap
from .target_eloss import AN_LAYER_MGCM2, entry_energy_for_estar, slice_energies

XNS = (2, 3, 4, 5)
FBD_CACHE = {}
PMUA = 6.2415e12            # particles per second in 1 pµA
EFF = 0.6                   # separator + detector efficiency assumed for the beam-time estimates
# scale of the random effect of a new reaction, δ_R ~ N(0, (TAU_SCALE·τ)²); 1 except in sensitivity variants whose
# settings.json sets "tau_scale" (reaction-level LOO calibration, shesim.loo_reaction)
TAU_SCALE = 1.0
# Optional fixed draws of the random effect δ_R, one array per group of `draws` (sensitivity analyses, e.g. the
# beam-level pooling of prereg_checks); None (default) draws δ_R ~ N(0, (TAU_SCALE·τ)²).
DELTA_FIXED = None


def wquant(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return np.interp(q, c, x[o])


def mixture(out, nsamp, rng):
    """Posterior draws from every combination with a prior weight per draw (evidence weight / number of draws).

    Within each evaporation model the numbers of draws are proportional to the evidence weights (nsamp draws per
    evaporation model), so that the WE-only and HF-only sub-mixtures are as well sampled as the full average."""
    ev = pd.read_csv(out / "evidence.csv")
    if "evap" not in ev:
        ev["evap"] = "WE"
    draws = []
    for evap, g in ev.groupby("evap"):
        wsum = g.weight.sum()
        for _, e in g.iterrows():
            n = int(round(nsamp * e.weight / wsum))
            if n == 0:
                continue
            post = np.load(out / f"posterior_{model_tag(e.trend, e['var'], e.set, e.evap)}.npy")
            draws.append((e.trend, e["var"], e.set, e.evap, post[rng.integers(0, len(post), n)], e.weight / n))
    return draws


def delta_weights(prob: Problem | None, v, d):
    """log-likelihood of reaction R's own data for draws (θ, δ): v (n, 7 or 8), d (n,)."""
    if prob is None:
        return np.zeros(len(d))
    return np.array([prob.loglike_delta(vi, di) for vi, di in zip(v, d)])


def sigma_draws(rx, emu, data, draws, rng, Ecm, hemu=None):
    """Thin-target σ_xn (fb) at the c.m. energies Ecm for every posterior draw of the mixture `draws`.

    Returns (S {xn: (n, len(Ecm))}, log weights (n,) = log prior weight + log-likelihood of R's own data,
    evaporation-model labels (n,), number of draws whose extrapolated barrier shift was clipped)."""
    cap, scr, pts, lim = data
    xm = scr.loc[rx, "x_m"] - 0.80
    zc = scr.loc[rx, "Z_CN"] - Z0
    nc = scr.loc[rx, "N_CN"] - N0
    Ecm = np.asarray(Ecm, float)
    sig, wts, labs, nclip = {x: [] for x in XNS}, [], [], 0
    for gi, (trend, var, st, evap, v, pw) in enumerate(draws):
        names = pnames(trend, evap)
        ig = names.index("g") if "g" in names else None
        Q = scr.loc[rx, qcol(st)]
        Es = Ecm + Q
        sc = interp_cap(cap, rx, var, Ecm)                                                # mb
        if "xb" in names:                    # fissility-dependent barrier of f(E*) (calibrate --xb); tilt unchanged
            ub = (scr.loc[rx, "B_Bass"] + Q - Es)[None, :] + (v[:, names.index("xb")]
                                                              * (scr.loc[rx, "x_m"] - XB_REF) / 0.01)[:, None]
            fe = 1.0 / (1.0 + np.exp(np.clip(ub / v[:, ID][:, None], -50, 50)))
        else:
            fe = 1.0 / (1.0 + np.exp(np.clip((scr.loc[rx, "B_Bass"] + Q - Es)[None, :] / v[:, ID][:, None], -50, 50)))
        tau = v[:, 5]
        d = rng.normal(0.0, TAU_SCALE * tau) if DELTA_FIXED is None else np.asarray(DELTA_FIXED[gi], float)
        own_p = pts[pts.reaction == rx]
        own_l = lim[lim.reaction == rx]
        prob = (Problem(emu, cap, scr, own_p, own_l, var, st, trend=trend, evap=evap, hemu=hemu)
                if len(own_p) + len(own_l) else None)
        th = v[:, :3].copy()
        if trend in BF_TRENDS:                              # extrapolated barrier shift, clipped to the design box
            trend_shift = v[:, ig] * zc + (v[:, names.index("h")] * nc if trend == "bfZN" else 0.0)
            th[:, 0] = v[:, 0] + trend_shift
            nclip += int(np.sum((th[:, 0] < BOX["dB"][0]) | (th[:, 0] > BOX["dB"][1])))
            th[:, 0] = np.clip(th[:, 0], *BOX["dB"])
            vv = v.copy()
            vv[:, 0] = th[:, 0] - trend_shift                # so that Problem (same reaction) sees the clipped shift
        else:
            vv = v
        wts.append(np.log(pw) + delta_weights(prob, vv, d))
        labs.append(np.full(len(v), evap))
        phi = features(scale(th))
        psi = hemu.features(scale(th), v[:, names.index("inertia")]) if evap_base(evap) == "HF" else None
        if is_fbd(evap):                                    # fusion by diffusion with the (clipped) barrier shift
            pf = FBD_CACHE.setdefault((rx, st), pcn_fbd.FBD(rx, st, B0=scr.loc[rx, "B0_SW"])).p_fus(
                Ecm, Es, np.nan_to_num(sc), v[:, 3], v[:, 4], th[:, 0])
            pcn = pf * 10.0 ** (d + (v[:, ig] * zc if trend == "pcnZ" else 0.0))[:, None]
        else:
            lp = v[:, 3] + v[:, 4] * xm + d + (v[:, ig] * zc if trend == "pcnZ" else 0.0)   # log10 P0 (n,)
            pcn = fe * 10.0 ** (lp[:, None] + v[:, IE][:, None] * ((Es - scr.loc[rx, "B_Bass"] - Q)[None, :] - E_TILT))
        for x in XNS:
            A = emu.rows(rx, st, x, Es)                                                   # (nE, NFEAT)
            ok = np.isfinite(A).all(1)
            lw = phi @ np.nan_to_num(A).T
            if psi is not None:
                B = hemu.rows(rx, st, x, Es)
                ok &= np.isfinite(B).all(1)
                lw = lw + psi @ np.nan_to_num(B).T
            lw = np.where(ok[None, :], lw, -np.inf)
            sig[x].append(np.nan_to_num(sc)[None, :] * 1e12 * 10.0 ** lw * pcn)              # fb
    return ({x: np.concatenate(sig[x]) for x in XNS}, np.concatenate(wts), np.concatenate(labs), nclip)


def predict_reaction(rx, emu, data, draws, rng, Egrid=np.arange(26.0, 55.0), hemu=None, thin=False):
    """σ_xn quantiles per entrance energy; thin=True: σ at the mid-target energy only (thin-target excitation
    function), for comparison with data at any target thickness. Rows per model mixture: models = all (BMA) and,
    when there are several evaporation models, WE and HF (sub-mixtures with their own evidence weights)."""
    scr = data[1]
    beam, tgt = rx.split("+")
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(tgt)
    fr = At / (At + Ap)
    Qmed = scr.loc[rx, "Q_med"]
    E0s = [entry_energy_for_estar(beam, tgt, Qmed, e) for e in Egrid]
    slices = [slice_energies(Ap, Zp, At, Zt, E0)[1].E_mid.values * fr for E0 in E0s]       # E_cm per slice
    if thin:
        slices = [np.array([s.mean()]) for s in slices]
    ns = len(slices[0])
    Ecm = np.concatenate(slices)                                                          # (nE0·ns,)
    S0, lw_, lab, nclip = sigma_draws(rx, emu, data, draws, rng, Ecm, hemu)
    W = np.exp(lw_ - lw_.max())
    rows = []
    S = {x: S0[x].reshape(len(lw_), len(E0s), ns).mean(axis=2) for x in XNS}
    S["sum"] = sum(S[x] for x in XNS)
    groups = [("all", np.ones(len(W), bool))] + ([(e, lab == e) for e in sorted(set(lab))] if len(set(lab)) > 1 else [])
    for name, m in groups:
        w = W[m]
        ess = w.sum() ** 2 / np.sum(w ** 2)
        wtot = W[m].sum() / W.sum()                          # posterior weight of this sub-mixture
        for j, (E0, Es_) in enumerate(zip(E0s, Egrid)):
            Emid = np.mean(slices[j]) / fr
            for x, arr in S.items():
                a = arr[m, j]
                q = wquant(a, w, [0.025, 0.16, 0.5, 0.84, 0.975])
                rows.append(dict(reaction=rx, models=name, E_entry=E0, E_lab_mid=Emid, Estar_mid=Es_, xn=str(x),
                                 p2p5=q[0], p16=q[1], med=q[2], p84=q[3], p97p5=q[4], mean=np.sum(w * a) / w.sum(),
                                 P_gt_10fb=np.sum(w * (a > 10)) / w.sum(), ess=ess, weight=wtot,
                                 frac_clipped=nclip / len(lw_)))
    return pd.DataFrame(rows)


def ranking(pr: pd.DataFrame, scr) -> pd.DataFrame:
    out = []
    if "models" in pr:
        pr = pr[pr.models == "all"]
    for (rx, x), g in pr.groupby(["reaction", "xn"]):
        g = g[np.isfinite(g.med) & (g.med > 0)]
        if g.empty:
            continue
        b = g.loc[g.med.idxmax()]
        At = nd.parse_nuclide(rx.split("+")[1])[1]
        Nt = AN_LAYER_MGCM2 * 1e-3 * 6.02214e23 / At                                     # atoms/cm²
        rate = b.med * 1e-39 * Nt * PMUA * 86400 * EFF                                    # events/day at 1 pµA
        out.append(dict(reaction=rx, CN=scr.loc[rx, "CN"], xn=x, E_entry=b.E_entry, E_lab_mid=b.E_lab_mid,
                        Estar_mid=b.Estar_mid, sigma_med_fb=b.med, sigma_16=b.p16, sigma_84=b.p84,
                        sigma_97p5=b.p97p5, P_gt_10fb=b.P_gt_10fb, days_per_event_1pmuA=1 / rate if rate > 0 else np.inf,
                        ess=b.ess, frac_clipped=b.frac_clipped))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior")
    ap.add_argument("--reactions", default=",".join(nd.CANDIDATES + ["50Ti+244Pu", "50Ti+242Pu", "54Cr+238U",
                                                                       "48Ca+249Bk", "48Ca+249Cf"]))
    ap.add_argument("-n", type=int, default=4000)
    ap.add_argument("--thin", default="50Ti+249Bk,50Ti+249Cf,50Ti+251Cf",
                    help="reactions for which the thin-target excitation function is also written")
    ap.add_argument("--out", default=None, help="output directory (default: the variant directory)")
    args = ap.parse_args()
    out = CAL / args.variant
    st = json.loads((out / "settings.json").read_text())
    set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False), st.get("poisson", 0), st.get("eplace", "v1"))
    global TAU_SCALE
    TAU_SCALE = float(st.get("tau_scale", 1.0))
    evaps = st.get("evaps", ["WE"])
    rng = np.random.default_rng(11)
    emu = Emulator()
    hemu = HFEmulator() if needs_hf(evaps) else None
    data = common_points(emu, load_data(st.get("prelim", "prelim" in args.variant)), hemu=hemu, evaps=evaps)
    draws = mixture(out, args.n, rng)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
    pr = pd.concat([predict_reaction(rx, emu, data, draws, rng, hemu=hemu) for rx in args.reactions.split(",")],
                   ignore_index=True)
    pr.to_csv(out / "predictions.csv", index=False, float_format="%.5g")
    if args.thin:
        th = pd.concat([predict_reaction(rx, emu, data, draws, rng, hemu=hemu, thin=True)
                        for rx in args.thin.split(",")], ignore_index=True)
        th.drop(columns="E_entry").to_csv(out / "predictions_thin.csv", index=False, float_format="%.5g")
    rk = ranking(pr, data[1])
    rk.to_csv(out / "ranking.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    best = rk[rk.xn != "sum"].sort_values("sigma_med_fb", ascending=False).groupby("reaction").head(1)
    print(best.sort_values("sigma_med_fb", ascending=False).round(3).to_string(index=False))
    print("→", out)


if __name__ == "__main__":
    main()
