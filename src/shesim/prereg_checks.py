"""Checks of the pre-registered ⁵⁰Ti+²⁴⁹Bk prediction that need the full posterior, not only the quantiles in the
frozen files, and the count-based test of a measured outcome.

The frozen files (paper/prereg_50Ti249Bk/prediction_*.csv) are not changed. Every number here is computed from the
stored posterior samples of the production variant with the same model mixture as shesim.predict and
shesim.experiment_design (σ per posterior draw, conditioned on the reaction's own data, target slices from CATIMA with
the beam straggling folded in).

Checks (python -m shesim.prereg_checks [--variant pcnprior_v2] [-n 16000]):
  1. Testability at DGFRS-2 (0.73 mg/cm², 2 pµA, ε uniform in 0.30–0.40, E* ≈ 41 MeV): predictive distribution of
     the number of events N for 50–365 beam days; the outcomes that a count-based test at the 95 % level would
     reject (P(N ≥ n) < 0.025 or P(N ≤ n) < 0.025); the beam time after which a null result would reject; and the
     type-I error of the rule written in the first draft (measured σ compared with the 95 % interval of σ, null
     results through a 90 % upper limit).
  2. Q value of ²⁹⁹119: the production mixture uses KEWPIE2's WS4 Q (WS4+BFWS4 carries 99 % of the weight). The
     calibration reactions (Z_CN = 112–118) use the same table, so a common offset is absorbed; the remaining error is
     the spread of ΔM(²⁹⁹119) − ΔM(²⁹⁷Og) between mass tables (σ_Q, from nuclear_data.mass_tables). The prediction is
     recomputed with W evaluated at E* + δ, δ ~ N(0, σ_Q²) per draw (capture and f(E*) depend on E_cm only).
  3. ⁵⁰Ti bias: reaction-level leave-one-out z of the two ⁵⁰Ti reactions (shesim.loo_reaction output), combined.
  4. Preliminary RIKEN limit for ⁵¹V+²⁴⁸Cm (same compound nucleus ²⁹⁹119, not in the calibration): predictive
     probability above the limit, and the ⁵⁰Ti+²⁴⁹Bk prediction if the limit is added as a zero-event observation
     (90 % CL; joint posterior draws, importance weights).
  5. ²⁴⁹Cf grown in from ²⁴⁹Bk (T½ = 327.2 d): Bk fraction, expected number of element-120 events from ⁵⁰Ti+²⁴⁹Cf in
     the same target and beam, as a fraction of all events.
  6. Leave-one-reaction-out accuracy per evaporation channel (model average, as shesim.prereg.loo_bma).

Score of a measured outcome (the test of Sec. VI of the paper):
  python -m shesim.prereg_checks score --events N (--dose IONS | --pmua I --days T) [--layer 0.73] [--entry MeV |
         --estar 41] [--ti 0.68] [--eff 0.30,0.40] [--bk-age-start D0] [--energy-sd 0] [--reaction 50Ti+249Bk]
  prints P(N ≤ n), P(N ≥ n), the verdict at the 95 % level and the log predictive probability of n.
Out: results/calib/<variant>/prereg_checks.json, prereg_checks_counts.csv, prereg_checks_q.csv
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

from . import nuclear_data as nd
from . import predict as _predict
from .calibrate import CAL, Emulator, HFEmulator, common_points, load_data, needs_hf, qcol, set_config
from .experiment_design import GH_W, GH_X, NA, NSLICE, TI_RHO, interp_rows, load_facilities
from .predict import PMUA, XNS, mixture, sigma_draws, wquant
from .target_eloss import slice_energies

RX = "50Ti+249Bk"
FACILITY = "DGFRS-2"
LAYER = 0.73                 # mg/cm² Bk, DGFRS-2 design layer (paper)
ESTAR_REF = 41.0
BK_T12 = 327.2               # d, NUBASE2020
DAYS = (50, 100, 200, 365)
RIKEN = ("51V+248Cm", 4.85)  # preliminary limit (fb), Cap2026 in the paper; treated as zero events at 90 % CL
CL90 = -math.log(0.1)        # 2.303 events
Q_REF_CN = (118, 297)        # heaviest calibration compound nucleus (⁴⁸Ca+²⁴⁹Cf)
Q_TABLES = ("WS4", "WS4+RBF", "FRDM2012", "FRDM1995", "KTUY05", "HFB-31")
DELTAS = np.round(np.arange(-2.0, 2.01, 0.25), 2)


# ----------------------------------------------------------------------------------------------- set-up
class Ctx:
    def __init__(self, variant, n, seed=17):
        self.out = CAL / variant
        st = json.loads((self.out / "settings.json").read_text())
        set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False),
                   st.get("poisson", 0), st.get("eplace", "v1"))
        _predict.TAU_SCALE = float(st.get("tau_scale", 1.0))
        evaps = st.get("evaps", ["WE"])
        self.emu = Emulator()
        self.hemu = HFEmulator() if needs_hf(evaps) else None
        self.data = common_points(self.emu, load_data(st.get("prelim", "prelim" in variant)), hemu=self.hemu,
                                  evaps=evaps)
        self.scr = self.data[1]
        self.draws = mixture(self.out, n, np.random.default_rng(seed))
        self.logpw = np.concatenate([np.full(len(v), math.log(pw)) for *_, v, pw in self.draws])
        self.fac, self.beams = load_facilities()

    def grid(self, rx):
        Q = self.scr.loc[rx, "Q_med"]
        return np.arange(np.floor(18.0 - Q), np.ceil(60.0 - Q) + 0.25, 0.25)

    def sigma(self, rx, seed, dq=0.0):
        """Thin-target σ_xn on the E_cm grid for every draw; W evaluated at E* + dq (MeV). Same seed → same δ_r."""
        data = self.data
        if dq:
            scr = self.scr.copy()
            for _, _, st, *_ in self.draws:
                scr.loc[rx, qcol(st)] = self.scr.loc[rx, qcol(st)] + dq
            data = (data[0], scr, data[2], data[3])
        g = self.grid(rx)
        S, lw, lab, _ = sigma_draws(rx, self.emu, data, self.draws, np.random.default_rng(seed), g, self.hemu)
        S["grid"] = g
        return S, lw


def weights(lw):
    w = np.exp(lw - lw.max())
    return w / w.sum()


def target_points(rx, E0, layer, ti):
    """E_cm quadrature points (slices × Gauss–Hermite) and weights; mean E* with Q_med."""
    beam, tgt = rx.split("+")
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(tgt)
    fr = At / (At + Ap)
    _, sl = slice_energies(Ap, Zp, At, Zt, E0, an_mgcm2=layer, ti_mgcm2=ti, n=NSLICE)
    Ecm = sl.E_mid.values * fr
    sE = sl.sigma_E.values * fr
    pts = (Ecm[:, None] + np.sqrt(2) * sE[:, None] * GH_X[None, :]).ravel()
    return pts, np.tile(GH_W, NSLICE) / NSLICE, Ecm.mean() + nd_q(rx), At


_SCR = {}


def nd_q(rx):
    return _SCR[rx]


def sbar(S, pts, wq, xs=XNS):
    return sum(interp_rows(S[x], S["grid"], pts) for x in xs) @ wq


def entry_for_estar(rx, estar, layer, ti):
    best = None
    for E0 in np.arange(270.0, 320.0, 0.5):
        e = target_points(rx, E0, layer, ti)[2]
        if best is None or abs(e - estar) < abs(best[1] - estar):
            best = (E0, e)
    return best


def count_pmf(mu, w, kmax=200):
    k = np.arange(kmax + 1)
    return k, (w[:, None] * poisson.pmf(k[None, :], mu[:, None])).sum(0)


def count_test(mu, w, n):
    """P(N ≤ n), P(N ≥ n), log P(N = n) and the Monte Carlo standard errors of the two tail probabilities
    (importance-weighted: se² = Σ w_i² (t_i − p)²)."""
    t_le = poisson.cdf(n, mu)
    t_ge = poisson.sf(n - 1, mu) if n > 0 else np.ones_like(mu)
    p_le, p_ge = float(w @ t_le), float(w @ t_ge)
    se = lambda t, p: float(np.sqrt(np.sum(w ** 2 * (t - p) ** 2)))                # noqa: E731
    pn = float(w @ poisson.pmf(n, mu))
    return p_le, p_ge, float(np.log(max(pn, 1e-300))), se(t_le, p_le), se(t_ge, p_ge)


# ----------------------------------------------------------------------------------------------- checks
def testability(ctx, S, w):
    f = ctx.fac.loc[FACILITY]
    ti = f.ti_um * TI_RHO / 10
    I = float(ctx.beams[(ctx.beams.facility == FACILITY) & (ctx.beams.beam == "50Ti")].I_pmua.iloc[0])
    E0, Es = entry_for_estar(RX, ESTAR_REF, LAYER, ti)
    pts, wq, _, At = target_points(RX, E0, LAYER, ti)
    sb = sbar(S, pts, wq)                                                    # fb per draw, target average
    Nt = LAYER * 1e-3 * NA / At
    rng = np.random.default_rng(5)
    eps = rng.uniform(f.epsH_lo, f.epsH_hi, len(w))
    q = wquant(sb, w, [0.025, 0.16, 0.5, 0.84, 0.975])
    rows, out = [], dict(E_entry=E0, Estar=Es, layer=LAYER, I_pmua=I, eps=[f.epsH_lo, f.epsH_hi],
                         sigma_q=dict(zip(("p2p5", "p16", "p50", "p84", "p97p5"), map(float, q))),
                         sigma_mean=float(w @ sb))
    for days in DAYS + (1000, 3000, 10000):
        for decay in (False, True):
            # time-averaged Bk fraction of a target that is fresh at the start of the irradiation
            fbk = (BK_T12 / (math.log(2) * days)) * (1 - 2 ** (-days / BK_T12)) if decay else 1.0
            lum = I * PMUA * 86400 * days * Nt * fbk * 1e-39                 # events per fb at ε = 1
            mu = lum * sb * eps
            k, pmf = count_pmf(mu, w, 400)
            cdf = np.cumsum(pmf)
            sf = 1.0 - np.concatenate([[0.0], cdf[:-1]])                     # P(N ≥ k)
            n_hi = int(k[np.argmax(sf < 0.025)])
            _, pge_hi, _, _, se_hi = count_test(mu, w, n_hi)
            _, pge_hm, _, _, se_hm = count_test(mu, w, n_hi - 1)
            # draft rule: σ̂ = n/(lum·ε̄) outside the 95 % interval of σ (n ≥ 1); null: 90 % UL below the 2.5 % quantile
            lum_e = lum * np.mean([f.epsH_lo, f.epsH_hi])
            sig_hat = k / lum_e
            rej_sigma = (k >= 1) & ((sig_hat > q[4]) | (sig_hat < q[0]))
            rej_null = (CL90 / lum_e) < q[0]
            typeI_draft = float(pmf[rej_sigma].sum() + (pmf[0] if rej_null else 0.0))
            n_lo_rej = [int(x) for x in k[(cdf < 0.025)]]
            typeI_count = float(pmf[(sf < 0.025)].sum() + pmf[cdf < 0.025].sum())
            rows.append(dict(days=days, bk_decay=decay, bk_frac=fbk, fb_per_event=1 / lum_e, mu_mean=float(w @ mu),
                             P0=float(pmf[0]), P_ge1=float(1 - pmf[0]), n_reject_high=n_hi,
                             P_ge_nhi=pge_hi, se_ge_nhi=se_hi, P_ge_nhi_minus1=pge_hm, se_ge_nhi_minus1=se_hm,
                             sigma_reject_high=n_hi / lum_e, n_reject_low=(max(n_lo_rej) if n_lo_rej else None),
                             null_rejects=bool(pmf[0] < 0.025), typeI_count=typeI_count,
                             typeI_draft_rule=typeI_draft, draft_null_rejects=bool(rej_null),
                             draft_n_reject_high=int(k[np.argmax((k >= 1) & (sig_hat > q[4]))])))
    R = pd.DataFrame(rows)
    # beam time after which a null result rejects (fresh target, no decay)
    lum1 = I * PMUA * 86400 * Nt * 1e-39
    t = np.geomspace(10, 1e7, 600)
    p0 = np.array([w @ np.exp(-lum1 * d * sb * eps) for d in t])
    out["days_null_rejects"] = float(np.interp(0.025, p0[::-1], t[::-1])) if p0[-1] < 0.025 else float("inf")
    out["days_draft_null_rejects"] = float(CL90 / (lum1 * np.mean([f.epsH_lo, f.epsH_hi]) * q[0]))
    return R, out, (pts, wq, Nt, I, eps, E0)


def q_study(ctx, w0):
    T = nd.mass_tables()
    d = [T[k].get((119, 299), np.nan) - T[k].get(Q_REF_CN, np.nan) for k in Q_TABLES]
    a = [T[k].get((119, 299), np.nan) for k in Q_TABLES]
    sig_rel, sig_abs = float(np.nanstd(d, ddof=1)), float(np.nanstd(a, ddof=1))
    Qmed = ctx.scr.loc[RX, "Q_med"]
    ecm41 = ESTAR_REF - Qmed
    lw0 = None
    res = {}
    for dq in DELTAS:
        S, lw = ctx.sigma(RX, seed=101, dq=float(dq))
        if dq == 0:
            lw0 = lw
        res[float(dq)] = (S, lw)
    rows = []
    rng = np.random.default_rng(3)
    for lab, sq in (("none", 0.0), ("relative", sig_rel), ("absolute", sig_abs)):
        dqs = rng.normal(0.0, sq, len(lw0)) if sq > 0 else np.zeros(len(lw0))
        idx = np.clip(np.round((dqs - DELTAS[0]) / 0.25).astype(int), 0, len(DELTAS) - 1)
        for x in list(XNS) + ["sum"]:
            vals = np.empty(len(lw0))
            lws = np.empty(len(lw0))
            for j, dq in enumerate(DELTAS):
                m = idx == j
                if not m.any():
                    continue
                S, lw = res[float(dq)]
                arr = sum(S[y] for y in XNS) if x == "sum" else S[x]
                vals[m] = interp_rows(arr[m], S["grid"], np.array([ecm41]))[:, 0]
                lws[m] = lw[m]
            ww = weights(lws)
            q = wquant(vals, ww, [0.025, 0.16, 0.5, 0.84, 0.975])
            rows.append(dict(q_unc=lab, sigma_Q=sq, xn=str(x), p2p5=q[0], p16=q[1], p50=q[2], p84=q[3], p97p5=q[4]))
    sets = sorted({st for _, _, st, *_ in ctx.draws})
    return pd.DataFrame(rows), dict(sigma_Q_rel=sig_rel, sigma_Q_abs=sig_abs, Q_med=float(Qmed),
                                    Q_by_set={st: float(ctx.scr.loc[RX, qcol(st)]) for st in sets},
                                    table_dM299_minus_297Og=dict(zip(Q_TABLES, map(float, d))))


def ti_bias(ctx):
    f = ctx.out / "loo_reaction_1_1.csv"                     # variants with their own LOO (e.g. _eauth)
    if not f.exists():
        f = CAL / "pcnprior_v2_loopost" / "loo_reaction_1_1.csv"
    if not f.exists():
        return {}
    L = pd.read_csv(f).set_index("reaction")
    ti = [r for r in L.index if r.startswith("50Ti")]
    z = L.loc[ti, "z"]
    zc = float(z.sum() / math.sqrt(len(z)))
    return dict(reactions=ti, z=[float(v) for v in z], rbar=[float(v) for v in L.loc[ti, "rbar"]],
                factor=[float(10 ** v) for v in L.loc[ti, "rbar"]], z_combined=zc, p_one_sided=float(1 - norm.cdf(zc)))


def riken(ctx, S_bk, lw_bk, tst):
    rx, lim = RIKEN
    S, lw = ctx.sigma(rx, seed=202)
    w = weights(lw)
    Qm = ctx.scr.loc[rx, "Q_med"]
    es = np.arange(30.0, 50.0)
    ssum = interp_rows(sum(S[x] for x in XNS), S["grid"], es - Qm)
    med = np.array([wquant(ssum[:, i], w, [0.5])[0] for i in range(len(es))])
    imax = int(np.argmax(med))
    p_above = [float(w @ (ssum[:, i] > lim)) for i in range(len(es))]
    # joint reweighting: zero events at the model maximum, 90 % CL → expected events = 2.303 σ/lim
    lw_joint = lw_bk + lw - ctx.logpw
    wj = weights(lw_joint + (-CL90 * ssum[:, imax] / lim))
    w0 = weights(lw_bk)
    pts, wq, Nt, I, eps, E0 = tst
    Qb = ctx.scr.loc[RX, "Q_med"]
    out = dict(reaction=rx, limit_fb=lim, Estar_max=float(es[imax]), median_max=float(med[imax]),
               p_above_at_max=p_above[imax], p_above_max_over_E=float(max(p_above)))
    for lab, ww in (("production", w0), ("with_riken_limit", wj)):
        s3 = interp_rows(S_bk[3], S_bk["grid"], np.array([ESTAR_REF - Qb]))[:, 0]
        q = wquant(s3, ww, [0.16, 0.5, 0.84])
        mu = I * PMUA * 86400 * 100 * Nt * 1e-39 * sbar(S_bk, pts, wq) * eps
        out[lab] = dict(sigma3n_thin_E41=[float(v) for v in q], P1_100d=float(ww @ (1 - np.exp(-mu))),
                        ess=float(1 / np.sum(ww ** 2)))
    return out


def cf_ingrowth(ctx, S_bk, lw_bk, tst):
    pts, wq, Nt, I, eps, E0 = tst
    rxc = "50Ti+249Cf"
    S_cf, lw_cf = ctx.sigma(rxc, seed=303)
    _SCR[rxc] = ctx.scr.loc[rxc, "Q_med"]
    f = ctx.fac.loc[FACILITY]
    ti = f.ti_um * TI_RHO / 10
    pts_c, wq_c, es_c, _ = target_points(rxc, E0, LAYER, ti)
    w = weights(lw_bk + lw_cf - ctx.logpw)
    sb_bk, sb_cf = sbar(S_bk, pts, wq), sbar(S_cf, pts_c, wq_c)
    out = dict(E_entry=E0, Estar_Cf=float(es_c), sigma_mean_Bk=float(w @ sb_bk), sigma_mean_Cf=float(w @ sb_cf),
               sigma_med_Bk=float(wquant(sb_bk, w, [0.5])[0]), sigma_med_Cf=float(wquant(sb_cf, w, [0.5])[0]),
               scenarios=[])
    lam = math.log(2) / BK_T12
    for t0, T in ((0, 100), (31, 100), (31, 195), (31, 365)):
        fbk = (math.exp(-lam * t0) - math.exp(-lam * (t0 + T))) / (lam * T)            # mean Bk fraction
        lum = I * PMUA * 86400 * T * Nt * 1e-39
        mu119, mu120 = lum * fbk * sb_bk * eps, lum * (1 - fbk) * sb_cf * eps
        out["scenarios"].append(dict(days_since_separation_at_start=t0, beam_days=T, bk_frac_mean=fbk,
                                     mu119_mean=float(w @ mu119), mu120_mean=float(w @ mu120),
                                     frac120_of_events=float((w @ mu120) / (w @ (mu119 + mu120))),
                                     P_ge1_120=float(w @ (1 - np.exp(-mu120))),
                                     P_ge1_119=float(w @ (1 - np.exp(-mu119)))))
    return out


def loo_by_channel(ctx):
    from .prereg import mixture_quantiles
    lo = pd.read_csv(ctx.out / "loo.csv")
    ev = pd.read_csv(ctx.out / "evidence.csv")
    if "evap" not in lo:
        lo["evap"] = "WE"
    wt = ev.set_index(["trend", "var", "set", "evap"]).weight
    lo["w"] = [wt.get(k, 0.0) for k in zip(lo.trend, lo["var"], lo.set, lo.evap)]
    rows = []
    for key, g in lo.groupby(["left_out", "xn", "Ecm", "sigma_pb"]):
        g = g[g.w > 0]
        sd = np.clip((g.pred_84 - g.pred_16).values / 2, 1e-3, None)
        q = mixture_quantiles(g.pred_med.values, sd, g.w.values, [0.025, 0.5, 0.975])
        y = g.y.iloc[0]
        rows.append(dict(xn=int(key[1]), res=y - q[1], in95=bool(q[0] <= y <= q[2])))
    R = pd.DataFrame(rows)
    return {str(x): dict(n=int(len(g)), mean=float(g.res.mean()), factor=float(10 ** g.res.mean()),
                         rms=float(np.sqrt((g.res ** 2).mean())), in95=float(g.in95.mean()))
            for x, g in R.groupby("xn")}


# ----------------------------------------------------------------------------------------------- score
def score(args):
    ctx = Ctx(args.variant, args.n)
    rx = args.reaction
    _SCR[rx] = ctx.scr.loc[rx, "Q_med"]
    S, lw = ctx.sigma(rx, seed=101)
    w = weights(lw)
    ti = args.ti
    E0 = args.entry if args.entry else entry_for_estar(rx, args.estar, args.layer, ti)[0]
    rng = np.random.default_rng(9)
    lo, hi = map(float, args.eff.split(","))
    eps = rng.uniform(lo, hi, len(w))
    At = nd.parse_nuclide(rx.split("+")[1])[1]
    Nt = args.layer * 1e-3 * NA / At
    if args.dose:
        dose, days = args.dose, None
    else:
        dose, days = args.pmua * PMUA * 86400 * args.days, args.days
    if args.bk_age_start is not None and days:
        lam = math.log(2) / BK_T12
        fbk = (math.exp(-lam * args.bk_age_start) - math.exp(-lam * (args.bk_age_start + days))) / (lam * days)
    else:
        fbk = args.bk_frac
    if args.energy_sd > 0:                     # beam-energy uncertainty: average over E0 ± sd (Gauss–Hermite)
        sb = sum(gw * sbar(S, *target_points(rx, E0 + math.sqrt(2) * args.energy_sd * gx, args.layer, ti)[:2])
                 for gx, gw in zip(GH_X, GH_W))
    else:
        sb = sbar(S, *target_points(rx, E0, args.layer, ti)[:2])
    mu = dose * Nt * fbk * 1e-39 * sb * eps
    p_le, p_ge, lp, se_le, se_ge = count_test(mu, w, args.events)
    verdict = "REJECTED" if min(p_le, p_ge) < 0.025 else "compatible"
    if min(abs(p_le - 0.025) / max(se_le, 1e-12), abs(p_ge - 0.025) / max(se_ge, 1e-12)) < 2:
        verdict += " (within 2 Monte Carlo standard errors of 0.025: rerun with a larger -n)"
    print(f"{rx}: E_entry {E0:.1f} MeV, layer {args.layer} mg/cm² (Bk fraction {fbk:.3f}), dose {dose:.3g}, "
          f"ε {lo}-{hi}\n  mean expected events {w @ mu:.3f}; observed n = {args.events}\n"
          f"  P(N ≤ n) = {p_le:.4f} ± {se_le:.4f}, P(N ≥ n) = {p_ge:.4f} ± {se_ge:.4f} (Monte Carlo), "
          f"log P(N = n) = {lp:.3f}\n  verdict at the 95 % level: {verdict}")


# ----------------------------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------------------------- beam-level pooling
BEAM_F = (0.0, 0.25, 0.5, 0.75)                 # share of τ² between beams: τ_b² = f τ², τ_w² = (1 − f) τ²
BGRID = np.arange(-4.0, 4.0001, 0.04)           # dex, grid of a beam offset b
GHB_X, GHB_W = np.polynomial.hermite.hermgauss(20)


def _delta_coefs(ctx, group):
    """For every draw of the mixture and every reaction of `group` (measured points and limits): coefficients of the
    log-likelihood of its random effect, L(δ) = c0 + c1 δ − ½ c2 δ² − Σ_l 10^(t_l + δ). Returns a list over the
    draw groups of (c0, c1, c2 (n, R), t (n, R, Lmax) with −inf padding, valid (n,))."""
    from .calibrate import Problem
    cap, scr, pts, lim = ctx.data
    p_ = pts[pts.reaction.isin(group)]
    l_ = lim[lim.reaction.isin(group)]
    out = []
    for trend, var, st, evap, v, pw in ctx.draws:
        prob = Problem(ctx.emu, cap, scr, p_, l_, var, st, trend=trend, evap=evap, hemu=ctx.hemu)
        R = len(prob.rx)
        nl = np.bincount([k for k, *_ in prob.limits], minlength=R) if prob.limits else np.zeros(R, int)
        L = max(1, int(nl.max()))
        c0, c1, c2 = (np.zeros((len(v), R)) for _ in range(3))
        T = np.full((len(v), R, L), -np.inf)
        ok = np.ones(len(v), bool)
        for i, vi in enumerate(v):
            P = prob.phis(vi)
            if P is None:
                ok[i] = False
                continue
            if len(prob.pts):
                s2 = prob.s2 + vi[6] ** 2
                r = prob.y - prob.mu_points(vi, P)
                c0[i] = np.bincount(prob.ri, -0.5 * r * r / s2 - 0.5 * np.log(2 * np.pi * s2), R)
                c1[i] = np.bincount(prob.ri, r / s2, R)
                c2[i] = np.bincount(prob.ri, 1 / s2, R)
            fill = np.zeros(R, int)
            for k, t in prob.limit_terms(vi, P):
                T[i, k, fill[k]] = t
                fill[k] += 1
        out.append((c0, c1, c2, T, ok))
    return out


def _beam_draws(coefs, tau, f, rng, chunk=500):
    """Posterior of the beam offset b on BGRID for each draw (prior N(0, f τ²); reactions of the group with δ = b + ε,
    ε ~ N(0, (1 − f) τ²) integrated by Gauss–Hermite) and one draw of b; returns (b draw, E[b], sd[b])."""
    c0, c1, c2, T, ok = coefs
    n = len(tau)
    tb, tw = np.sqrt(f) * tau, np.sqrt(1 - f) * tau
    bd, bm, bs = np.zeros(n), np.zeros(n), np.zeros(n)
    lgw = np.log(GHB_W / np.sqrt(np.pi))
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        m = sl.stop - sl.start
        d = BGRID[None, :, None] + np.sqrt(2) * tw[sl][:, None, None] * GHB_X[None, None, :]      # (m, B, K)
        lp = -0.5 * (BGRID[None, :] / tb[sl][:, None]) ** 2                                       # (m, B)
        for k in range(c0.shape[1]):
            Lk = (c0[sl, k][:, None, None] + c1[sl, k][:, None, None] * d - 0.5 * c2[sl, k][:, None, None] * d * d)
            for j in range(T.shape[2]):
                tk = T[sl, k, j][:, None, None]
                Lk = Lk - np.where(np.isfinite(tk), 10.0 ** np.minimum(np.where(np.isfinite(tk), tk, 0.0) + d, 30), 0)
            lp = lp + np.logaddexp.reduce(Lk + lgw[None, None, :], axis=2)
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        bm[sl] = p @ BGRID
        bs[sl] = np.sqrt(np.maximum(p @ BGRID ** 2 - bm[sl] ** 2, 0))
        cdf = np.cumsum(p, 1)
        idx = (cdf < rng.uniform(size=m)[:, None]).sum(1)
        bd[sl] = BGRID[np.minimum(idx, len(BGRID) - 1)] + rng.uniform(-0.02, 0.02, m)
    bad = ~ok
    bd[bad], bm[bad], bs[bad] = rng.normal(0, tb[bad]), 0.0, tb[bad]
    return bd, bm, bs


def beam_pool(ctx, n_seed=303):
    """Beam-level partial pooling (sensitivity analysis, no refit of the global parameters): δ_r = b_beam + ε_r with
    b_beam ~ N(0, f τ²) and ε_r ~ N(0, (1 − f) τ²) for each posterior draw; the ⁵⁰Ti offset b_Ti is inferred from the
    other ⁵⁰Ti reactions (points and limits; ⁵⁰Ti+²⁴⁹Bk's own limit enters through the weights of sigma_draws as
    in production), and the prediction uses δ = b_Ti + ε_new. f = 0 is the production model. Also reported: the
    offset of the ⁴⁸Ca reactions in the same model (a proxy for the shift of α a refit would make)."""
    cap, scr, pts, lim = ctx.data
    rx_all = sorted(set(pts.reaction) | set(lim.reaction))
    ti = [r for r in rx_all if r.startswith("50Ti+") and r != RX]
    ca = [r for r in rx_all if r.startswith("48Ca+")]
    print("⁵⁰Ti group:", ti, flush=True)
    co_ti, co_ca = _delta_coefs(ctx, ti), _delta_coefs(ctx, ca)
    taus = [v[:, 5] for *_, v, pw in ctx.draws]
    rows, res = [], dict(ti_group=ti, ca_group=ca)
    for f in BEAM_F:
        rng = np.random.default_rng(n_seed)
        dl, sm, sb_, cm = [], [], [], []
        for g, (t_, cti, cca) in enumerate(zip(taus, co_ti, co_ca)):
            if f == 0.0:
                dl.append(rng.normal(0.0, t_))
                sm.append(np.zeros(len(t_)))
                sb_.append(np.zeros(len(t_)))
                cm.append(np.zeros(len(t_)))
                continue
            bd, bm, bs = _beam_draws(cti, t_, f, rng)
            _, cmm, _ = _beam_draws(cca, t_, f, rng)
            dl.append(bd + rng.normal(0.0, np.sqrt(1 - f) * t_))
            sm.append(bm)
            sb_.append(bs)
            cm.append(cmm)
        _predict.DELTA_FIXED = dl
        try:
            S, lw = ctx.sigma(RX, seed=101)
        finally:
            _predict.DELTA_FIXED = None
        w = weights(lw)
        R, t_out, _ = testability(ctx, S, w)
        r100 = R[(R.days == 100) & (~R.bk_decay)].iloc[0]
        pw = np.concatenate([np.full(len(t_), 1.0) for t_ in taus])
        bti, bca = np.concatenate(sm), np.concatenate(cm)
        row = dict(f=f, b_ti_mean=float(np.average(bti, weights=pw)), b_ti_sd=float(np.average(np.concatenate(sb_), weights=pw)),
                   b_ca_mean=float(np.average(bca, weights=pw)), ratio_ti=float(10 ** np.average(bti, weights=pw)),
                   sigma_p16=t_out["sigma_q"]["p16"], sigma_p50=t_out["sigma_q"]["p50"],
                   sigma_p84=t_out["sigma_q"]["p84"], sigma_p2p5=t_out["sigma_q"]["p2p5"],
                   sigma_p97p5=t_out["sigma_q"]["p97p5"], sigma_mean=t_out["sigma_mean"],
                   P_ge1_100d=float(r100.P_ge1), n_reject_high_100d=int(r100.n_reject_high),
                   days_null_rejects=t_out["days_null_rejects"])
        rows.append(row)
        print(row, flush=True)
    res["rows"] = rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="checks", choices=["checks", "score", "beampool"])
    ap.add_argument("--variant", default="pcnprior_v2")
    ap.add_argument("-n", type=int, default=16000, help="posterior draws (fixed seeds: the paper numbers use 16000)")
    ap.add_argument("--reaction", default=RX)
    ap.add_argument("--events", type=int, default=0)
    ap.add_argument("--dose", type=float, default=None, help="integrated beam dose (ions)")
    ap.add_argument("--pmua", type=float, default=2.0)
    ap.add_argument("--days", type=float, default=100.0)
    ap.add_argument("--layer", type=float, default=LAYER, help="actinide layer (mg/cm²) at separation")
    ap.add_argument("--bk-frac", type=float, default=1.0, help="time-averaged Bk fraction of the layer")
    ap.add_argument("--bk-age-start", type=float, default=None, help="days since Bk separation at the start")
    ap.add_argument("--entry", type=float, default=None, help="beam energy before the backing (MeV)")
    ap.add_argument("--estar", type=float, default=ESTAR_REF, help="mid-target E* (Q_med) if --entry is not given")
    ap.add_argument("--ti", type=float, default=1.5 * TI_RHO / 10, help="Ti backing (mg/cm²)")
    ap.add_argument("--eff", default="0.30,0.40")
    ap.add_argument("--energy-sd", type=float, default=0.0, help="beam-energy uncertainty (MeV, 1σ)")
    args = ap.parse_args()
    if args.cmd == "score":
        return score(args)
    ctx = Ctx(args.variant, args.n)
    _SCR[RX] = ctx.scr.loc[RX, "Q_med"]
    if args.cmd == "beampool":
        res = beam_pool(ctx)
        (ctx.out / "prereg_beampool.json").write_text(json.dumps(res, indent=1, default=float))
        print(pd.DataFrame(res["rows"]).round(3).to_string(index=False))
        return
    S, lw = ctx.sigma(RX, seed=101)
    w = weights(lw)
    R, t_out, tst = testability(ctx, S, w)
    R.to_csv(ctx.out / "prereg_checks_counts.csv", index=False, float_format="%.5g")
    Qtab, q_out = q_study(ctx, w)
    Qtab.to_csv(ctx.out / "prereg_checks_q.csv", index=False, float_format="%.5g")
    res = dict(variant=args.variant, n=args.n, testability=t_out, q=q_out, ti_bias=ti_bias(ctx),
               riken=riken(ctx, S, lw, tst), cf=cf_ingrowth(ctx, S, lw, tst), loo_channel=loo_by_channel(ctx))
    (ctx.out / "prereg_checks.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    print(Qtab[Qtab.xn.isin(["3", "4", "sum"])].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("testability",)}, indent=1, default=float)[:4000])
    print(json.dumps(t_out, indent=1, default=float))
    print("→", ctx.out)


if __name__ == "__main__":
    main()
