"""Experiment design per separator (PLAN stage 7, minimal version): beam energy, target thickness, expected events,
beam power on the target and Bρ, from the posterior of a calibration variant.

For every candidate reaction and facility (data/experiment/facilities.csv, beams.csv; every number with its source):
  * thin-target σ_xn(E_cm) for each posterior draw (predict.sigma_draws: same model mixture and same conditioning on
    the reaction's own data as shesim.predict);
  * actinide layer d (mg/cm², as AnO2) on the facility's Ti backing, entry energy E0: CATIMA slices; the beam
    energy straggling of each slice is folded in with 5-point Gauss–Hermite; σ̄(E0, d) = slice average of Σ_xn σ_xn;
  * events in T beam days: μ = I · T · N(d) · σ̄ · ε_eff, with I the facility's beam intensity for the projectile
    (published or flagged "assumed") and ε_eff the effective efficiency (separator × chain detection), drawn
    uniformly from the facility's range for ⁴⁸Ca or for heavier projectiles. ε_eff for ⁵⁰Ti is back-calculated
    from published experiments (events / (dose · N · σ)): 0.33–0.34 at DGFRS-2 (²⁴²Pu+⁵⁰Ti) and 0.37 at BGS
    (²⁴⁴Pu+⁵⁰Ti, relative to the cyclotron-exit intensity), i.e. well below the 0.6 used so far;
  * P(N ≥ 1), P(N ≥ 2) = posterior averages of the Poisson probabilities; E0 is chosen per d to maximise P(N ≥ 1)
    (≈ maximum expected number of events while μ ≪ 1);
  * beam power in backing + layer, W = ΔE (MeV) × I (pµA), compared with the largest power demonstrated at that
    facility (I_heat = intensity at which that power is reached);
  * Bρ of the dominant channel's recoil at mid-target: H2 q̄ = −1.415 + 3.299 v/v0 (DGFRS data, arXiv:2010.06202);
    He: q̄ scaled from ²⁵⁴No at TASCA (prediction_sheet.brho_he; gives 2.32 Tm for ²⁹³Ts where TASCA set 2.20 Tm).
ε_eff is taken as independent of d: transmission data exist only for 0.4–0.76 mg/cm², and CATIMA's angular
straggling for recoils at 0.1–0.2 MeV/u (≈ 170 mrad through 0.3 mg/cm²) is not reliable. Rows with d above
the largest thickness used at the facility are flagged (beyond_demo).

Run:  python -m shesim.experiment_design --variant pcnprior_v2 [-n 2000] [--days 100]
Out:  results/calib/<variant>/design_grid.csv, design_best.csv, design_summary.csv, fig_design.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import nuclear_data as nd
from .calibrate import CAL, Emulator, HFEmulator, common_points, load_data, needs_hf, set_config
from . import predict as _predict
from .predict import PMUA, XNS, mixture, sigma_draws
from .prediction_sheet import brho_he
from .target_eloss import energy_through, material_ti, slice_energies

FAC = nd.ROOT / "data" / "experiment"
NA = 6.02214076e23
TI_RHO = 4.506                       # g/cm³ → 1 µm Ti = 0.4506 mg/cm²
DGRID = np.array([0.3, 0.4, 0.5, 0.6, 0.73, 0.8, 1.0, 1.2])
NSLICE = 10
GH_X, GH_W = np.polynomial.hermite.hermgauss(5)
GH_W = GH_W / np.sqrt(np.pi)
PLANNED = {("50Ti+249Bk", "DGFRS-2"), ("54Cr+248Cm", "DGFRS-2"), ("50Ti+249Cf", "BGS"),
           ("54Cr+243Am", "SHANS2")}                            # running or announced campaigns
# reference energy of a campaign besides the optimum: E* ≈ 41 MeV, where the highest 50Ti+242Pu cross section was
# measured (DGFRS-2, PRC 113, 014614), is the energy JINR used for 50Ti and the one its data favour
REF_ESTAR = {("50Ti+249Bk", "DGFRS-2"): 41.0}
# beam days already run without an event: IMP, 54Cr+243Am at SHANS2, 83 d, preliminary limit 60 fb (she_xs.csv).
# The run is treated as 83 days of the designed exposure (the assumed rate is within ×1.25 of the sensitivity implied
# by the limit); each posterior draw is reweighted by exp(−λ·T0).
NULL_RUNS = {("54Cr+243Am", "SHANS2"): 83.0}


def days_p50(lam, w):
    """Beam days after which P(N ≥ 1) = 0.5 for draw rates lam (events/day) with weights w (sum 1)."""
    tt = np.geomspace(1, 1e5, 400)
    p = np.array([w @ (1 - np.exp(-lam * t)) for t in tt])
    return float(np.interp(0.5, p, tt)) if p[-1] > 0.5 else np.inf


def load_facilities():
    fac = pd.read_csv(FAC / "facilities.csv").set_index("facility")
    beams = pd.read_csv(FAC / "beams.csv")
    return fac, beams


def brho_h2(A, E_MeV):
    v = np.sqrt(2 * E_MeV / (A * nd.AMU_MEV)) * 137.036
    q = -1.415 + 3.299 * v
    return 0.022674 * A * v / q, v, q


def demo_power(f):
    """Beam power (W) in backing + layer for the facility's demonstrated irradiation."""
    Zp, Ap = nd.parse_nuclide(f.demo_beam)
    Zt, At = nd.parse_nuclide(f.demo_target)
    E0 = 6.0 * Ap                                                  # ≈ 6 MeV/u at the entrance
    _, sl = slice_energies(Ap, Zp, At, Zt, E0, an_mgcm2=f.demo_d, ti_mgcm2=f.ti_um * TI_RHO / 10, n=NSLICE)
    return (E0 - sl.E_out.iloc[-1]) * f.demo_pmua


def interp_rows(S, grid, x):
    """Linear interpolation of every row of S (n, len(grid)) at x (m,) on a uniform grid; 0 outside."""
    h = grid[1] - grid[0]
    t = (x - grid[0]) / h
    i = np.clip(np.floor(t).astype(int), 0, len(grid) - 2)
    w = t - i
    out = S[:, i] * (1 - w) + S[:, i + 1] * w
    out[:, (x < grid[0]) | (x > grid[-1])] = 0.0
    return out


def design_reaction(rx, S, W, scr, fac, beams, rng, days):
    """Grid over (facility, d, E0) for one reaction; S: {xn: (n, nE)} thin-target σ (fb) on the E_cm grid S["grid"]."""
    beam, tgt = rx.split("+")
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(tgt)
    fr = At / (At + Ap)
    Q = scr.loc[rx, "Q_med"]
    grid = S["grid"]
    Ssum = sum(S[x] for x in XNS)
    ws = W / W.sum()
    wq = np.tile(GH_W, NSLICE) / NSLICE
    rows, best = [], []
    for fname, f in fac.iterrows():
        b = beams[(beams.facility == fname) & (beams.beam == beam)]
        if b.empty:
            continue
        I, Istat = float(b.I_pmua.iloc[0]), b.status.iloc[0]
        lo, hi = (f.eps48_lo, f.eps48_hi) if beam == "48Ca" else (f.epsH_lo, f.epsH_hi)
        eps = rng.uniform(lo, hi, len(W))
        ti = f.ti_um * TI_RHO / 10                                  # mg/cm²
        Pdemo = demo_power(f)
        # entry energies: mid-target E* from ≈ 24 to 54 MeV for every layer thickness
        Elab_lo = (24.0 - Q) / fr
        Elab_hi = (54.0 - Q) / fr
        dE_ti = Elab_hi - energy_through(Ap, Zp, Elab_hi, material_ti(ti))[0]
        E0s = np.arange(np.floor(Elab_lo + 0.5 * dE_ti), np.ceil(Elab_hi + 1.6 * dE_ti) + 0.5, 0.5)
        eref, T0 = REF_ESTAR.get((rx, fname)), NULL_RUNS.get((rx, fname))
        for d in DGRID:
            Nt = d * 1e-3 * NA / At
            top = ref = None
            for E0 in E0s:
                _, sl = slice_energies(Ap, Zp, At, Zt, E0, an_mgcm2=d, ti_mgcm2=ti, n=NSLICE)
                Ecm = sl.E_mid.values * fr
                sE = sl.sigma_E.values * fr
                pts = (Ecm[:, None] + np.sqrt(2) * sE[:, None] * GH_X[None, :]).ravel()
                sbar = interp_rows(Ssum, grid, pts) @ wq                                   # fb (n,)
                mu = I * PMUA * 86400 * days * Nt * sbar * 1e-39 * eps                     # events in `days`
                dEtot = E0 - sl.E_out.iloc[-1]
                r = dict(reaction=rx, facility=fname, d=d, E_entry=E0, E_lab_mid=Ecm.mean() / fr,
                         Estar_mid=Ecm.mean() + Q, dEstar_layer=(sl.E_in.iloc[0] - sl.E_out.iloc[-1]) * fr,
                         sigma_mean_fb=ws @ sbar, mu_mean=ws @ mu,
                         P1=ws @ (1 - np.exp(-mu)), P2=ws @ (1 - np.exp(-mu) * (1 + mu)),
                         power_W=dEtot * I, I_pmua=I, I_status=Istat, I_heat=Pdemo / dEtot,
                         beyond_demo=bool(d > 1.05 * f.d_demo), planned=(rx, fname) in PLANNED)
                rows.append(r)
                if top is None or r["P1"] > top[0]["P1"]:
                    top = (r, mu, pts)
                if eref is not None and (ref is None or abs(r["Estar_mid"] - eref) < abs(ref[0]["Estar_mid"] - eref)):
                    ref = (r, mu)
            r, mu, pts = top
            r = dict(r, edge=bool(r["E_entry"] in (E0s[0], E0s[-1])))
            o = np.argsort(mu)
            c = np.cumsum(ws[o])
            r["mu_16"], r["mu_med"], r["mu_84"] = np.interp([0.16, 0.5, 0.84], c, mu[o])
            lam = mu / days                                                                # events per beam day
            r["days_P50"] = days_p50(lam, ws)
            if ref is not None:                                       # same layer at the reference energy
                rr, mr = ref
                r.update(Eref_Estar=rr["Estar_mid"], Eref_E_entry=rr["E_entry"], Eref_sigma_fb=rr["sigma_mean_fb"],
                         Eref_mu_mean=rr["mu_mean"], Eref_P1=rr["P1"], Eref_days_P50=days_p50(mr / days, ws))
            if T0 is not None:                                        # conditional on T0 beam days without an event
                wn = ws * np.exp(-lam * T0)
                P0 = wn.sum()
                wn = wn / P0
                r.update(null_days=T0, null_P0=P0, null_mu_mean=wn @ mu, null_P1=wn @ (1 - np.exp(-mu)),
                         null_days_P50=days_p50(lam, wn))
            r["days_per_event"] = 1 / (ws @ lam) if ws @ lam > 0 else np.inf
            frac = {x: float(ws @ (interp_rows(S[x], grid, pts) @ wq)) for x in XNS}       # channel composition
            tot = sum(frac.values())
            for x in XNS:
                r[f"frac_{x}n"] = frac[x] / tot if tot > 0 else np.nan
            xdom = max(frac, key=frac.get)
            Acn, Zcn = Ap + At, Zp + Zt
            Aer = Acn - xdom
            Eer = r["E_lab_mid"] * Ap / Acn * Aer / Acn        # ER energy at the CN velocity (isotropic ν emission)
            bp, v, q = brho_h2(Aer, Eer) if f.gas == "H2" else brho_he(Aer, Zcn, Eer)
            r.update(xn_dom=f"{xdom}n", product=f"{Aer}{nd.symbol(Zcn)}", Brho_Tm=bp, q_mean=q, v_over_v0=v)
            best.append(r)
    return pd.DataFrame(rows), pd.DataFrame(best)


def plot(best, fac, out, days):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = [k for k in sorted(PLANNED) if ((best.reaction == k[0]) & (best.facility == k[1])).any()]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    cols = ["#2a6fbb", "#d9822b", "#3a9a5b", "#8e5bb5"]
    for c, (rx, fn) in zip(cols, pairs):
        b = best[(best.reaction == rx) & (best.facility == fn)].sort_values("d")
        dd = fac.loc[fn, "d_demo"]
        lab = f"{rx} @ {fn}"
        for k, col in enumerate(["P1", "E_entry"]):
            ins, out_ = b[b.d <= dd * 1.05], b[b.d >= b.d[b.d <= dd * 1.05].max()]
            ax[k].plot(ins.d, ins[col], "-o", color=c, ms=4, lw=1.8, label=lab)
            ax[k].plot(out_.d, out_[col], "--", color=c, lw=1.4)
            ax[k].plot(out_.d.iloc[1:], out_[col].iloc[1:], "o", mfc="white", mec=c, ms=4)
    ax[0].set_ylabel(f"P(N ≥ 1) in {days:.0f} beam days")
    ax[1].set_ylabel("optimal beam energy before the backing (MeV)")
    for a in ax:
        a.set_xlabel("actinide layer d (mg/cm²)")
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42))
    ax[0].text(0.01, 0.99, "solid: d ≤ largest layer used at that separator\ndashed, open: thicker (transmission assumed unchanged)",
               transform=ax[0].transAxes, fontsize=7.5, va="top", color="0.35")
    fig.suptitle("Running or announced campaigns: discovery probability and beam energy vs target thickness", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_design.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior_v2")
    ap.add_argument("--reactions", default=",".join(nd.CANDIDATES))
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--days", type=float, default=100.0)
    args = ap.parse_args()
    out = CAL / args.variant
    st = json.loads((out / "settings.json").read_text())
    set_config(st.get("emu", "v1"), st.get("qsource", "screen"), st.get("hf_emu", "quad"), st.get("xb", False), st.get("poisson", 0), st.get("eplace", "v1"))
    _predict.TAU_SCALE = float(st.get("tau_scale", 1.0))      # sensitivity variants only (shesim.loo_reaction)
    evaps = st.get("evaps", ["WE"])
    rng = np.random.default_rng(17)
    emu = Emulator()
    hemu = HFEmulator() if needs_hf(evaps) else None
    data = common_points(emu, load_data(st.get("prelim", "prelim" in args.variant)), hemu=hemu, evaps=evaps)
    scr = data[1]
    draws = mixture(out, args.n, rng)
    fac, beams = load_facilities()
    grids, bests = [], []
    for rx in args.reactions.split(","):
        beam, tgt = rx.split("+")
        Ap = nd.parse_nuclide(beam)[1]
        At = nd.parse_nuclide(tgt)[1]
        Q = scr.loc[rx, "Q_med"]
        grid = np.arange(np.floor(18.0 - Q), np.ceil(60.0 - Q) + 0.25, 0.25)            # E_cm (MeV)
        S, lw, lab, nclip = sigma_draws(rx, emu, data, draws, rng, grid, hemu)
        S["grid"] = grid
        W = np.exp(lw - lw.max())
        g, b = design_reaction(rx, S, W, scr, fac, beams, rng, args.days)
        grids.append(g)
        bests.append(b)
        print(f"{rx}: done ({len(g)} grid points)", flush=True)
    G = pd.concat(grids, ignore_index=True)
    B = pd.concat(bests, ignore_index=True)
    G.to_csv(out / "design_grid.csv", index=False, float_format="%.5g")
    B.to_csv(out / "design_best.csv", index=False, float_format="%.5g")
    # summary: at the largest thickness used at the facility (d_demo), and the gain at 0.73 and 1.0 mg/cm²
    summ = []
    for (rx, fn), b in B.groupby(["reaction", "facility"]):
        dd = fac.loc[fn, "d_demo"]
        r0 = b.iloc[(b.d - dd).abs().argmin()]
        row = r0.to_dict()
        for dref in (0.73, 1.0):
            r1 = b.iloc[(b.d - dref).abs().argmin()]
            row[f"gain_mu_d{dref}"] = r1.mu_mean / r0.mu_mean if r0.mu_mean > 0 else np.nan
        summ.append(row)
    Sm = pd.DataFrame(summ)
    keep = ["reaction", "facility", "planned", "d", "E_entry", "E_lab_mid", "Estar_mid", "dEstar_layer",
            "sigma_mean_fb", "mu_mean", "mu_16", "mu_med", "mu_84", "P1", "P2", "days_P50", "days_per_event",
            "xn_dom", "product", "frac_3n", "frac_4n", "Brho_Tm", "q_mean", "power_W", "I_pmua", "I_status",
            "I_heat", "edge", "gain_mu_d0.73", "gain_mu_d1.0"]
    keep += [c for c in ("Eref_Estar", "Eref_E_entry", "Eref_sigma_fb", "Eref_mu_mean", "Eref_P1", "Eref_days_P50",
                         "null_days", "null_P0", "null_mu_mean", "null_P1", "null_days_P50") if c in Sm]
    Sm = Sm[keep].sort_values(["planned", "P1"], ascending=[False, False])
    Sm.to_csv(out / "design_summary.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(Sm[["reaction", "facility", "planned", "d", "E_entry", "Estar_mid", "mu_mean", "mu_16", "mu_84", "P1",
              "days_P50", "xn_dom", "Brho_Tm", "power_W", "I_status", "gain_mu_d1.0"]].round(3).to_string(index=False))
    plot(B, fac, out, args.days)
    print("→", out)


if __name__ == "__main__":
    main()
