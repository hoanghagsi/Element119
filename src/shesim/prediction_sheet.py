"""Prediction sheet for experimentalists: optimal energies, expected events, decay chains, rough Bρ.

For each candidate reaction (results/calib/<variant>/predictions.csv from shesim.predict):
  * best E_lab (entrance of the Ti backing) per channel, σ median [16–84 %] and 97.5 % upper value;
  * beam dose and days per event at 1 pµA for 0.5 mg/cm² actinide and 60 % overall efficiency;
  * α-decay chains of the 3n and 4n products: measured T½/Q_α where known (NUBASE/AME, results/halflife/
    exp_decay_Z90plus.csv), otherwise the 7-chain model ensemble of shesim.halflife (island_map.csv), Q_α = median over
    the 7 mass tables; the chain is followed while α is the dominant branch;
  * Bρ in He: Bρ = 0.0227 A (v/v0)/q̄ (Tm), q̄ scaled with the Bohr form (v/v0) Z^{1/3} from the average charge
    of ²⁵⁴No measured at TASCA in He (q̄ ≈ 6.6 at v/v0 ≈ 2.41, 0.8 mbar); empirical scatter ≈ ±10 %.

  * per separator (if shesim.experiment_design has been run for the variant): layer, beam energy, expected events
    and P(N ≥ 1) per 100 beam days with the facility's beam intensity and ε_eff, Bρ in the facility's gas, beam
    power (sheet_facilities.csv; shesim.experiment_design). The days-per-event column of sheet_summary keeps the old
    convention (1 pµA, 0.5 mg/cm², ε = 0.6), which is optimistic by ≈ 1.7 for ⁵⁰Ti and heavier beams.
  * structural alternative: if the variant <variant>_fbd exists (same data, P_CN from fusion by
    diffusion), its σ at the same beam energy, its own optimum, and its P(N ≥ 1) per separator are added as
    *_alt columns. The alternative is NOT part of the model average: it under-predicts left-out ⁵⁰Ti and ⁵⁴Cr data by
    ×7–8. It shows how much the result depends on the form of P_CN.

Run:  python -m shesim.prediction_sheet [--variant pcnprior] [--alt <variant>_fbd | --alt none]
Out:  results/calib/<variant>/sheet_summary.csv, sheet_chains.csv[, sheet_facilities.csv]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import halflife as hl
from . import nuclear_data as nd
from .calibrate import CAL
from .predict import EFF, PMUA
from .target_eloss import AN_LAYER_MGCM2

HL = nd.ROOT / "results" / "halflife"
Q_NO, V_NO, Z_NO = 6.6, 2.41, 102          # TASCA ²⁵⁴No in He (Mainz/GSI annual report 2010, A12)
MASSES = [c["mass"] for c in hl.CHAINS.values()]


def nuclide(Z, A):
    return f"{A}{nd.symbol(Z)}"


def qalpha_models(Z, A):
    q = [hl.model_q(m, np.array([Z]), np.array([A]))["Qa"][0] for m in MASSES]
    q = np.array([x for x in q if np.isfinite(x)])
    return (np.median(q), q.min(), q.max()) if len(q) else (np.nan, np.nan, np.nan)


def chain(Z0, A0, exp, isl, nmax=9):
    rows = []
    Z, A = Z0, A0
    for _ in range(nmax):
        e = exp[(exp.Z == Z) & (exp.A == A)]
        m = isl[(isl.Z == Z) & (isl.A == A)]
        qm, qlo, qhi = qalpha_models(Z, A)
        if len(e) and np.isfinite(e.T12.iloc[0]):
            r = e.iloc[0]
            bA = r.bA if pd.notna(r.bA) else (1.0 if "A" in str(r.decay).split("~")[0][:2] else 0.0)
            bSF = r.bSF if pd.notna(r.bSF) else 0.0
            row = dict(nucleus=nuclide(Z, A), Z=Z, A=A, known=True, T12_s=r.T12, T12_16=np.nan, T12_84=np.nan,
                       decay=r.decay, b_alpha=bA, b_SF=bSF, Qa=r.Qa if pd.notna(r.Qa) else qm, Qa_src="AME"
                       if pd.notna(r.Qa) else "models")
        elif len(m):
            r = m.iloc[0]
            row = dict(nucleus=nuclide(Z, A), Z=Z, A=A, known=False, T12_s=10 ** r.logT_p50,
                       T12_16=10 ** r.logT_p16, T12_84=10 ** r.logT_p84, decay=r["mode"], b_alpha=r.b_A,
                       b_SF=r.b_SF, Qa=qm, Qa_src="models")
        else:
            break
        row.update(Qa_models_min=qlo, Qa_models_max=qhi,
                   Ea=row["Qa"] * (A - 4) / A if np.isfinite(row["Qa"]) else np.nan)
        rows.append(row)
        if not (row["b_alpha"] >= 0.5):
            break
        Z, A = Z - 2, A - 4
    return pd.DataFrame(rows)


def brho_he(A, Z, E_MeV):
    v = np.sqrt(2 * E_MeV / (A * nd.AMU_MEV)) * 137.036                     # v/v0
    q = Q_NO * (v / V_NO) * (Z / Z_NO) ** (1 / 3)
    return 0.0227 * A * v / q, v, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior")
    ap.add_argument("--alt", default=None, help="structural-alternative variant (default <variant>_fbd if present)")
    args = ap.parse_args()
    out = CAL / args.variant
    alt_name = args.alt or f"{args.variant}_fbd"
    alt = CAL / alt_name if alt_name != "none" and (CAL / alt_name / "predictions.csv").exists() else None
    pa = pd.read_csv(alt / "predictions.csv", dtype={"xn": str}) if alt else None
    pr = pd.read_csv(out / "predictions.csv")
    rk = pd.read_csv(out / "ranking.csv")
    exp = pd.read_csv(HL / "exp_decay_Z90plus.csv")
    isl = pd.read_csv(HL / "island_map.csv")
    summ, chains = [], []
    for rx in nd.CANDIDATES:
        if rx not in set(rk.reaction):
            continue
        beam, tgt = rx.split("+")
        Zp, Ap = nd.parse_nuclide(beam)
        Zt, At = nd.parse_nuclide(tgt)
        Zc, Ac = Zp + Zt, Ap + At
        Nt = AN_LAYER_MGCM2 * 1e-3 * 6.02214e23 / At
        for x in ("2", "3", "4", "5"):
            r = rk[(rk.reaction == rx) & (rk.xn == x)]
            if r.empty:
                continue
            r = r.iloc[0]
            Aer = Ac - int(x)
            E_er = r.E_lab_mid * Ap / Ac                                     # recoil energy at mid-target
            bp, v, q = brho_he(Aer, Zc, E_er)
            per_ev = 1 / (r.sigma_med_fb * 1e-39 * Nt * EFF)                    # beam particles per event
            summ.append(dict(reaction=rx, product=nuclide(Zc, Aer), xn=f"{x}n", E_entry=r.E_entry,
                             E_lab_mid=r.E_lab_mid, Estar_mid=r.Estar_mid, sigma_med_fb=r.sigma_med_fb,
                             sigma_16=r.sigma_16, sigma_84=r.sigma_84, sigma_97p5=r.sigma_97p5,
                             P_gt_10fb=r.P_gt_10fb, dose_per_event=per_ev,
                             days_per_event_1pmuA=per_ev / (PMUA * 86400), E_recoil=E_er, v_over_v0=v,
                             q_He=q, Brho_He=bp))
            if pa is not None:
                a = pa[(pa.reaction == rx) & (pa.models == "all") & (pa.xn == x)]
                if len(a):
                    k = (a.E_entry - r.E_entry).abs().idxmin()                # same beam energy
                    b = a.loc[a.med.idxmax()]                                   # the alternative's own optimum
                    summ[-1].update(sigma_alt_med=a.loc[k, "med"], sigma_alt_16=a.loc[k, "p16"],
                                    sigma_alt_84=a.loc[k, "p84"], sigma_alt_opt=b.med, Estar_alt_opt=b.Estar_mid,
                                    alt_variant=alt_name)
            if x in ("3", "4"):
                c = chain(Zc, Aer, exp, isl)
                chains.append(c.assign(reaction=rx, channel=f"{x}n", step=range(len(c))))
    s = pd.DataFrame(summ)
    c = pd.concat(chains, ignore_index=True) if chains else pd.DataFrame(columns=["reaction", "channel"])
    s.to_csv(out / "sheet_summary.csv", index=False, float_format="%.4g")
    c.to_csv(out / "sheet_chains.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print(c[c.reaction == "50Ti+249Bk"].round(3).to_string(index=False))
    if (out / "design_summary.csv").exists():
        d = pd.read_csv(out / "design_summary.csv")
        cols = ["reaction", "facility", "planned", "d", "E_entry", "Estar_mid", "dEstar_layer", "mu_mean", "mu_16",
                "mu_84", "P1", "P2", "days_P50", "xn_dom", "product", "Brho_Tm", "q_mean", "power_W", "I_pmua",
                "I_status", "Eref_Estar", "Eref_E_entry", "Eref_sigma_fb", "Eref_mu_mean", "Eref_P1", "Eref_days_P50",
                "null_days", "null_P0", "null_mu_mean", "null_P1", "null_days_P50"]
        f = d[[k for k in cols if k in d]].rename(columns={"d": "layer_mgcm2", "P1": "P_ge1_100d", "P2": "P_ge2_100d",
                                                          "mu_mean": "events_100d_mean", "mu_16": "events_100d_p16",
                                                          "mu_84": "events_100d_p84"})
        if alt is not None and (alt / "design_summary.csv").exists():
            da = pd.read_csv(alt / "design_summary.csv")[["reaction", "facility", "Estar_mid", "mu_mean", "P1"]]
            f = f.merge(da.rename(columns={"Estar_mid": "Estar_mid_alt", "mu_mean": "events_100d_mean_alt",
                                           "P1": "P_ge1_100d_alt"}), on=["reaction", "facility"], how="left")
        f.to_csv(out / "sheet_facilities.csv", index=False, float_format="%.4g")
        print(f[f.planned].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
