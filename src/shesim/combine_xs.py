"""First-generation combination σ_ER,xn = σ_cap(CCFULL) × P_CN × W_sur,xn(KEWPIE2) with a regression of P_CN.

Superseded by shesim.calibrate; kept because calibrate and predict use its data and capture helpers. Steps:
 1. For each measured point (σ_exp, mid-target E_lab or E*), each CCFULL variant and each KEWPIE2 mass/barrier set:
      P_CN,implied = σ_exp / (σ_cap(E_cm) · W_sur,xn(E* = E_cm + Q_model))
 2. P_CN(E*) = P0 / (1 + exp[(E*_B − E*)/Δ]) (Zagrebaev & Greiner 2008, Δ = 4 MeV, E*_B at the Bass barrier);
    regression of log10 P0 on x_m, one point per reaction.
    Leave-one-reaction-out tests with 50Ti+244Pu and 54Cr+238U.
 3. Prediction of σ_3n, σ_4n(E) for 50Ti+249Bk, averaged over the target thickness with CATIMA slices.

Run:  python -m shesim.combine_xs [--wsur results/physics/kewpie2_wsur_base.csv]
Ra:    results/physics/pcn_implied.csv, pcn_fit.csv, prediction_50Ti+249Bk.csv, fig_*.png
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import nuclear_data as nd
from .target_eloss import slice_energies

PH = nd.ROOT / "results" / "physics"
QCOL = {"FRDM95+MN": "Q_FRDM1995", "FRDM95+TF": "Q_FRDM1995", "KTUY+K": "Q_KTUY05", "WS4+BFWS4": "Q_WS4"}
# Q used by KEWPIE2 itself (E* − E_cm of its output), per set. W_xn(E*) must be read at E* = E_cm + this Q: the
# reaction_screen Q of the same mass table (QCOL) is 0.50–0.75 MeV higher, which read W ≈ 0.6 MeV too high in E*
# (corrected in calibration v2). Columns are added to the screen table by add_model_q.
QK = {st: f"Qk_{st}" for st in QCOL}
CAP_VARIANTS = ["rot6_p2", "B0_rot6_p2"]
TARGET = "50Ti+249Bk"


def kewpie_q(path=PH / "kewpie2_wsur_base.csv") -> pd.DataFrame:
    """KEWPIE2's own Q value (MeV) per reaction (rows) and set (columns): median of E* − E_cm of the reference run."""
    b = pd.read_csv(path, usecols=["reaction", "set", "tag", "Estar", "Ecm_kewpie"])
    b = b[b.tag == "base"]
    return (b.Estar - b.Ecm_kewpie).groupby([b.reaction, b.set]).median().unstack()


def add_model_q(scr: pd.DataFrame) -> pd.DataFrame:
    """Add the columns QK[set] (KEWPIE2's Q) to the reaction_screen table (indexed by reaction)."""
    q = kewpie_q()
    for st, c in QK.items():
        scr[c] = q[st].reindex(scr.index) if st in q else np.nan
    return scr


def load_inputs(wsur_file):
    cap = pd.read_csv(PH / "ccfull_capture.csv")
    ws = pd.read_csv(wsur_file)
    scr = add_model_q(pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction"))
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    return cap, ws, scr, xs


def interp_cap(cap, rxn, var, Ecm):
    c = cap[(cap.reaction == rxn) & (cap.variant == var)].sort_values("Ecm")
    if c.empty:                                             # variant not available for this reaction
        return np.full_like(np.atleast_1d(np.asarray(Ecm, dtype=float)), np.nan)
    y = np.interp(Ecm, c.Ecm, np.log(np.clip(c.sigma_cap_mb, 1e-30, None)), left=np.nan, right=np.nan)
    return np.exp(y)


def interp_wsur(ws, rxn, mset, xn, Estar):
    Estar = np.atleast_1d(np.asarray(Estar, dtype=float))
    w = ws[(ws.reaction == rxn) & (ws.set == mset) & (ws.xn == xn) & (ws.tag.isin(["base", "HF"]))]
    w = w.sort_values("Estar")
    if w.empty:
        return np.full_like(Estar, np.nan)
    y = np.interp(Estar, w.Estar, np.log(np.clip(w.Wsur, 1e-300, None)), left=np.nan, right=np.nan)
    return np.exp(y)


E_TOL = 3.0          # MeV: tolerated disagreement between E_lab (mid-target) and the authors' E*
E_OUTLIER = 6.0      # MeV: rows farther than this from E* − Q_med do not quote a mid-target E_lab (auth_dq)
# Placement of the data in energy. "v1" (production): E*-path rows use E*_paper − Q_med. "auth" (sensitivity
# variant, calibrate --eplace auth): they use E*_paper − Q_auth, with Q_auth − Q_med of the compound nucleus taken
# from the rows of the same CN that quote both a mid-target E_lab and the authors' E* (auth_dq); the E_TOL test
# then compares E_lab with that Q_auth. Set by calibrate.set_config.
EPLACE = {"mode": "v1"}


def cn_key(projectile, target):
    Zp, Ap = nd.parse_nuclide(projectile)
    Zt, At = nd.parse_nuclide(target)
    return Zp + Zt, Ap + At


def auth_dq(xs, scr):
    """{(Z_CN, A_CN): Q_auth − Q_med} in MeV from the rows (measured or limits) that quote a mid-target E_lab and the
    authors' E*: Q_auth = E*_paper − E_lab·A_t/(A_t+A_p). The difference depends only on the CN mass (projectile and
    target masses are measured), so it carries over to other reactions of the same CN. Rows with
    |E_lab·f + Q_med − E*_paper| > E_OUTLIER (E_lab not at mid-target, e.g. SHIP 2012) are skipped; median per CN."""
    d = xs[xs.E_lab_MeV.notna() & xs.Estar_mid.notna()]
    acc = {}
    for r in d.itertuples():
        rx = f"{r.projectile}+{r.target}"
        if rx not in scr.index:
            continue
        Zp, Ap = nd.parse_nuclide(r.projectile)
        Zt, At = nd.parse_nuclide(r.target)
        dq = r.Estar_mid - r.E_lab_MeV * At / (At + Ap) - scr.loc[rx, "Q_med"]
        if abs(dq) <= E_OUTLIER:
            acc.setdefault((Zp + Zt, Ap + At), []).append(dq)
    return {k: float(np.median(v)) for k, v in acc.items()}


def row_dq(r, dqmap):
    """Q_auth − Q_med for one data row (0 in the production mode or without a usable row of the same CN)."""
    if EPLACE["mode"] != "auth":
        return 0.0
    return dqmap.get(cn_key(r.projectile, r.target), 0.0)


def data_ecm(E_lab, Estar_mid, f, Qm, dq=0.0):
    """E_cm of one data row (measured point or upper limit): E_lab·A_t/(A_t+A_p), the DGFRS/BGS mid-target
    convention, unless it disagrees with the authors' E* by more than E_TOL; then E*_mid − Q_med (e.g. TASCA and
    SHIP quote E_lab in front of the target). dq = Q_auth − Q_med shifts the E* path (EPLACE "auth"; 0 in
    production). Returns (E_cm, "Elab" | "Estar") or (nan, None)."""
    E_from_lab = E_lab * f if pd.notna(E_lab) else np.nan
    E_from_star = Estar_mid - Qm - dq if pd.notna(Estar_mid) else np.nan
    if np.isfinite(E_from_lab) and (not np.isfinite(E_from_star) or abs(E_from_lab - E_from_star) <= E_TOL):
        return E_from_lab, "Elab"
    if np.isfinite(E_from_star):
        return E_from_star, "Estar"
    return np.nan, None


def measured_points(xs, scr, cap_rxns):
    d = xs[(xs.upper_limit == 0) & xs.sigma_pb.notna() & xs.channel.str.fullmatch(r"\dn")].copy()
    d["reaction"] = d.projectile + "+" + d.target
    d = d[d.reaction.isin(cap_rxns)]
    d["xn"] = d.channel.str[0].astype(int)
    dqmap = auth_dq(xs, scr) if EPLACE["mode"] == "auth" else {}
    out = []
    for _, r in d.iterrows():
        Zp, Ap = nd.parse_nuclide(r.projectile)
        Zt, At = nd.parse_nuclide(r.target)
        f = At / (At + Ap)
        Ecm, src = data_ecm(r.E_lab_MeV, r.Estar_mid, f, scr.loc[r.reaction, "Q_med"], row_dq(r, dqmap))
        if src is None:
            continue
        # log10 uncertainty from the lower/upper bounds (asymmetric Poisson) -> symmetric standard deviation in log
        if pd.notna(r.err_lo_pb) and pd.notna(r.err_hi_pb):
            lo, hi = r.sigma_pb - r.err_lo_pb, r.sigma_pb + r.err_hi_pb
            slog = 0.5 * (np.log10(hi) - np.log10(max(lo, r.sigma_pb * 0.1)))
        elif pd.notna(r.n_events) and r.n_events > 0:              # errors not transcribed: Poisson from N
            slog = 1.0 / (np.log(10) * np.sqrt(r.n_events))
        else:                                                      # neither: a factor of 2 (typical for few events)
            slog = 0.30
        out.append(dict(reaction=r.reaction, xn=r.xn, Ecm=Ecm, Ecm_from=src, sigma_pb=r.sigma_pb, slog=slog,
                        facility=r.facility, year=r.year, x_m=scr.loc[r.reaction, "x_m"],
                        Z1Z2=scr.loc[r.reaction, "Z1Z2"]))
    return pd.DataFrame(out)


DELTA = 4.0          # MeV, Zagrebaev & Greiner PRC 78 034610 (2008)
S_INT = 0.30         # dex: minimum intrinsic uncertainty of log P0 per reaction (model structure)


def f_energy(Estar, EB):
    """Energy factor of P_CN: 1/(1+exp[(E*_B − E*)/Δ]), E*_B = E* at the Bass barrier."""
    return 1.0 / (1.0 + np.exp((EB - Estar) / DELTA))


def implied_pcn(pts, cap, ws, scr):
    rows = []
    for var in CAP_VARIANTS:
        for mset, qc in QK.items():
            for _, p in pts.iterrows():
                Q = scr.loc[p.reaction, qc]
                EB = scr.loc[p.reaction, "B_Bass"] + Q
                Es = p.Ecm + Q
                sc = interp_cap(cap, p.reaction, var, p.Ecm)
                W = interp_wsur(ws, p.reaction, mset, p.xn, Es)[0]
                fe = f_energy(Es, EB)
                ok = sc > 0 and W > 0
                rows.append(dict(p.to_dict(), cap_variant=var, set=mset, Q=Q, Estar_model=Es, EstarB=EB,
                                 sigma_cap_mb=sc, Wsur=W, fE=fe,
                                 P_CN=p.sigma_pb * 1e-9 / (sc * W) if ok else np.nan,
                                 P0=p.sigma_pb * 1e-9 / (sc * W * fe) if ok else np.nan))
    return pd.DataFrame(rows)


def per_reaction(imp, col="P0"):
    g = imp[imp[col].notna() & (imp[col] > 0)].assign(lp=lambda d: np.log10(d[col]))
    a = g.groupby(["cap_variant", "set", "reaction"]).agg(lp=("lp", "mean"), sd=("lp", "std"), n=("lp", "size"),
                                                          x_m=("x_m", "first"), Z1Z2=("Z1Z2", "first")).reset_index()
    a["sd"] = a.sd.fillna(0.0)
    a["s"] = np.sqrt(a.sd ** 2 / a.n + S_INT ** 2)
    return a


def fit_pcn(agg, exclude=()):
    """log10 P0 = α + β (x_m − 0.80), one point per reaction; the predictive error includes the parameter variance and the residual scatter."""
    res = []
    for (var, mset), g in agg.groupby(["cap_variant", "set"]):
        g = g[~g.reaction.isin(exclude)]
        if len(g) < 3:
            continue
        x = g.x_m.values - 0.80
        y = g.lp.values
        w = 1 / g.s.values ** 2
        A = np.vstack([np.ones_like(x), x]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        a, b = cov @ (A.T @ (w * y))
        r = y - a - b * x
        chi2 = np.sum(w * r ** 2) / max(len(y) - 2, 1)
        res.append(dict(cap_variant=var, set=mset, alpha=a, beta=b, cov_aa=cov[0, 0], cov_ab=cov[0, 1],
                        cov_bb=cov[1, 1], chi2_red=chi2, rms=np.sqrt(np.mean(r ** 2)), n=len(y),
                        excluded=",".join(exclude)))
    return pd.DataFrame(res)


def predict_logpcn(fit_row, x_m):
    x = x_m - 0.80
    m = fit_row.alpha + fit_row.beta * x
    s = np.sqrt((fit_row.cov_aa + 2 * x * fit_row.cov_ab + x ** 2 * fit_row.cov_bb) * max(fit_row.chi2_red, 1)
                + fit_row.rms ** 2)
    return m, s


def sigma_model(cap, ws, scr, rxn, var, mset, lp, Ecm, xn):
    Q = scr.loc[rxn, QK[mset]]
    EB = scr.loc[rxn, "B_Bass"] + Q
    Es = np.atleast_1d(Ecm) + Q
    return interp_cap(cap, rxn, var, np.atleast_1d(Ecm)) * interp_wsur(ws, rxn, mset, xn, Es) * f_energy(Es, EB) \
        * 10 ** lp * 1e12                                                    # mb → fb


def predict_target(cap, ws, scr, fits, E_entries):
    beam, tgt = TARGET.split("+")
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(tgt)
    f = At / (At + Ap)
    xm = scr.loc[TARGET, "x_m"]
    rows = []
    for E0 in E_entries:
        E1, sl = slice_energies(Ap, Zp, At, Zt, E0)
        Ecm_sl = sl.E_mid.values * f
        for _, fr in fits.iterrows():
            lp, slp = predict_logpcn(fr, xm)
            for xn in (2, 3, 4, 5):
                sig = np.nanmean(sigma_model(cap, ws, scr, TARGET, fr.cap_variant, fr.set, lp, Ecm_sl, xn))
                rows.append(dict(E_entry=E0, E_mid=sl.E_mid.mean(), Ecm_mid=Ecm_sl.mean(),
                                 Estar_mid=Ecm_sl.mean() + scr.loc[TARGET, "Q_med"],
                                 cap_variant=fr.cap_variant, set=fr.set, xn=xn, log10_P0=lp, slog_P0=slp,
                                 sigma_fb=sig))
    return pd.DataFrame(rows)


def ensemble(pr, nsamp=4000, seed=1):
    """Pool the model combinations (equal weights) and the log P0 uncertainty of each -> median, 16–84 %."""
    rng = np.random.default_rng(seed)
    out = []
    for (E0, xn), g in pr.groupby(["E_entry", "xn"]):
        samp = []
        for _, r in g.iterrows():
            if not np.isfinite(r.sigma_fb) or r.sigma_fb <= 0:
                continue
            samp.append(np.log10(r.sigma_fb) + rng.normal(0, r.slog_P0, nsamp // len(g)))
        if not samp:
            continue
        s = np.concatenate(samp)
        out.append(dict(E_entry=E0, E_mid=g.E_mid.iloc[0], Estar_mid=g.Estar_mid.iloc[0], xn=xn,
                        sigma_med=10 ** np.median(s), sigma_16=10 ** np.percentile(s, 16),
                        sigma_84=10 ** np.percentile(s, 84), combo_min=g.sigma_fb.min(), combo_max=g.sigma_fb.max()))
    return pd.DataFrame(out)


TASCA_S_FB = 65.0      # one-event sensitivity, 50Ti+249Bk, TASCA (Khuyagbaatar et al. PRC 102 064602 (2020))
TASCA_ELAB_MID = 281.5


def tasca_sigma(cap, ws, scr, fr, lp):
    Ecm = TASCA_ELAB_MID * 249 / 299
    return sum(np.nan_to_num(sigma_model(cap, ws, scr, TARGET, fr.cap_variant, fr.set, lp, Ecm, xn)[0])
               for xn in (2, 3, 4, 5))


def ensemble_conditioned(pr, cap, ws, scr, fits, nsamp=4000, seed=2):
    """As ensemble(), with each log P0 draw weighted by the Poisson P(0 events) = exp(−σ_model(TASCA)/S)."""
    rng = np.random.default_rng(seed)
    xm = scr.loc[TARGET, "x_m"]
    draws = {}
    for _, fr in fits.iterrows():
        m, s = predict_logpcn(fr, xm)
        lp = rng.normal(m, s, nsamp)
        base = tasca_sigma(cap, ws, scr, fr, 0.0)          # σ khi log P0 = 0
        w = np.exp(-base * 10 ** lp / TASCA_S_FB)
        draws[(fr.cap_variant, fr.set)] = (lp, w, m)
    out = []
    for (E0, xn), g in pr.groupby(["E_entry", "xn"]):
        ls, ws_ = [], []
        for _, r in g.iterrows():
            lp, w, m = draws[(r.cap_variant, r.set)]
            if not np.isfinite(r.sigma_fb) or r.sigma_fb <= 0:
                continue
            ls.append(np.log10(r.sigma_fb) - r.log10_P0 + lp)
            ws_.append(w)
        if not ls:
            continue
        l, w = np.concatenate(ls), np.concatenate(ws_)
        o = np.argsort(l)
        c = np.cumsum(w[o]) / w.sum()
        q = lambda p: 10 ** l[o][np.searchsorted(c, p)]
        out.append(dict(E_entry=E0, E_mid=g.E_mid.iloc[0], Estar_mid=g.Estar_mid.iloc[0], xn=xn,
                        sigma_med=q(0.5), sigma_16=q(0.16), sigma_84=q(0.84), sigma_95=q(0.95)))
    acc = {k: float(v[1].mean()) for k, v in draws.items()}
    return pd.DataFrame(out), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsur", default=str(PH / "kewpie2_wsur_base.csv"))
    args = ap.parse_args()
    cap, ws, scr, xs = load_inputs(args.wsur)
    pts = measured_points(xs, scr, cap.reaction.unique())
    imp = implied_pcn(pts, cap, ws, scr)
    imp.to_csv(PH / "pcn_implied.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    agg = per_reaction(imp)
    agg.to_csv(PH / "pcn_per_reaction.csv", index=False, float_format="%.4g")
    print("inferred log10 P0_CN (asymptotic P_CN, Zagrebaev–Greiner energy factor divided out, Δ=4 MeV):")
    print(agg.pivot_table(index=["reaction"], columns=["cap_variant", "set"], values="lp").round(2).to_string(), "\n")
    print("scatter (sd) between the points of one reaction:")
    print(agg.pivot_table(index=["reaction"], columns=["set"], values="sd", aggfunc="mean").round(2).to_string(), "\n")

    fits = fit_pcn(agg)
    loo = []
    for rx in agg.reaction.unique():
        fl = fit_pcn(agg, exclude=(rx,))
        for _, fr in fl.iterrows():
            g = agg[(agg.reaction == rx) & (agg.cap_variant == fr.cap_variant) & (agg.set == fr.set)]
            if g.empty:
                continue
            m, s = predict_logpcn(fr, g.x_m.iloc[0])
            loo.append(dict(left_out=rx, cap_variant=fr.cap_variant, set=fr.set, pred=m, spred=s, obs=g.lp.iloc[0],
                            z=(g.lp.iloc[0] - m) / s))
    loo = pd.DataFrame(loo)
    fits.to_csv(PH / "pcn_fit.csv", index=False, float_format="%.5g")
    loo.to_csv(PH / "pcn_leave_one_out.csv", index=False, float_format="%.4g")
    print("Fit log10 P0 = α + β(x_m − 0.80):\n", fits.round(3).to_string(index=False), "\n")
    print("Leave-one-out: z = (inferred − predicted)/σ_predicted")
    print(loo.pivot_table(index="left_out", columns=["cap_variant", "set"], values="z").round(2).to_string(), "\n")

    from .target_eloss import entry_energy_for_estar
    E40 = entry_energy_for_estar("50Ti", "249Bk", scr.loc[TARGET, "Q_med"], 40.0)
    grid = np.round(np.arange(E40 - 20, E40 + 17, 1.0), 1)
    pr = predict_target(cap, ws, scr, fits, grid)
    pr.to_csv(PH / f"prediction_{TARGET}.csv", index=False, float_format="%.5g")
    ens = ensemble(pr)
    ens.to_csv(PH / f"prediction_{TARGET}_ensemble.csv", index=False, float_format="%.5g")
    best = pr[pr.xn.isin([3, 4])].groupby(["cap_variant", "set", "xn"]).apply(
        lambda g: g.loc[g.sigma_fb.idxmax(), ["E_entry", "E_mid", "Estar_mid", "sigma_fb", "log10_P0", "slog_P0"]],
        include_groups=False)
    print(f"{TARGET}: maximum σ_xn per model combination (0.5 mg/cm² Bk on 0.68 mg/cm² Ti):\n",
          best.round(2).to_string(), "\n")
    print("Combination (equal weights) — σ (fb) median [16–84 %]:")
    e = ens[ens.xn.isin([3, 4])].copy()
    e["txt"] = e.apply(lambda r: f"{r.sigma_med:7.1f} [{r.sigma_16:6.1f}–{r.sigma_84:7.1f}]", axis=1)
    print(e.pivot_table(index=["E_entry", "E_mid", "Estar_mid"], columns="xn", values="txt", aggfunc="first")
          .iloc[::2].to_string())

    ensc, acc = ensemble_conditioned(pr, cap, ws, scr, fits)
    ensc.to_csv(PH / f"prediction_{TARGET}_ensemble_tasca.csv", index=False, float_format="%.5g")
    print("\nMean P(0 events at TASCA) per combination (compatibility with the null result):")
    print({f"{k[0]}|{k[1]}": round(v, 3) for k, v in acc.items()})
    print("\nCombination CONDITIONED on TASCA (< 65 fb at 281.5 MeV) — σ (fb) median [16–84 %], 95 %:")
    e = ensc[ensc.xn.isin([3, 4])].copy()
    e["txt"] = e.apply(lambda r: f"{r.sigma_med:6.1f} [{r.sigma_16:5.1f}–{r.sigma_84:6.1f}] <{r.sigma_95:6.1f}", axis=1)
    print(e.pivot_table(index=["E_entry", "E_mid", "Estar_mid"], columns="xn", values="txt", aggfunc="first")
          .iloc[::2].to_string())

    # Check against the TASCA upper limit (mid-target E_lab 281.5 MeV, σ < 65 fb, one event)
    Ecm = 281.5 * 249 / 299
    chk = []
    for _, fr in fits.iterrows():
        lp, _ = predict_logpcn(fr, scr.loc[TARGET, "x_m"])
        tot = sum(np.nan_to_num(sigma_model(cap, ws, scr, TARGET, fr.cap_variant, fr.set, lp, Ecm, xn)[0])
                  for xn in (2, 3, 4, 5))
        chk.append(dict(cap_variant=fr.cap_variant, set=fr.set, sigma_sum_fb=tot))
    print("\nmodel σ(2n..5n) at E_lab=281.5 MeV (TASCA 2020, limit < 65 fb):")
    print(pd.DataFrame(chk).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
