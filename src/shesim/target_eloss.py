"""Beam energy loss in the target (CATIMA/pycatima) -> E_lab, E_cm, E* in the actinide layer.

The default geometry follows the rotating targets of DGFRS-2 (JINR) and TASCA: the beam crosses the Ti backing first,
then the actinide-oxide layer. pycatima thicknesses are in g/cm².

Run:  python -m shesim.target_eloss
Out:  results/physics/target_eloss_<reaction>.csv and a printed summary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pycatima as catima

from . import nuclear_data as nd

OUT = nd.ROOT / "results" / "physics"

# Target assumptions: Ti backing 1.5 µm = 0.68 mg/cm²; actinide layer as AnO2.
TI_BACKING_MGCM2 = 0.68
AN_LAYER_MGCM2 = 0.50          # mg/cm² of the actinide element (oxygen not included)
N_SLICES = 20                  # slices of the actinide layer for the E* distribution


def material_ti(mgcm2: float):
    m = catima.Material([[0, 22, 1]])
    m.thickness(mgcm2 * 1e-3)
    m.density(4.506)
    return m


def material_anO2(A: int, Z: int, an_mgcm2: float):
    """AnO2 oxide; total thickness (g/cm²) from the actinide areal mass."""
    m = catima.Material([[A, Z, 1], [16, 8, 2]])
    tot = an_mgcm2 * (A + 32.0) / A
    m.thickness(tot * 1e-3)
    m.density(11.0)
    return m, tot


def energy_through(Ap: int, Zp: int, E_lab: float, mat):
    """Return (total E_out in MeV, sigma_E in MeV) after one layer."""
    p = catima.Projectile(Ap, Zp)
    p(E_lab / Ap)
    r = catima.calculate(p, mat)
    return r.Eout * Ap, r.sigma_E * Ap


def slice_energies(Ap, Zp, At, Zt, E_entry, an_mgcm2=AN_LAYER_MGCM2, ti_mgcm2=TI_BACKING_MGCM2,
                   n=N_SLICES):
    """Beam (lab) energy at the middle of each slice of the actinide layer and the accumulated straggling."""
    E1, s1 = energy_through(Ap, Zp, E_entry, material_ti(ti_mgcm2))
    res = []
    E, var = E1, s1 ** 2
    for i in range(n):
        m, _ = material_anO2(At, Zt, an_mgcm2 / n)
        Eo, so = energy_through(Ap, Zp, E, m)
        res.append(dict(i=i, E_in=E, E_out=Eo, E_mid=0.5 * (E + Eo), sigma_E=np.sqrt(var + 0.5 * so ** 2)))
        var += so ** 2
        E = Eo
    return E1, pd.DataFrame(res)


def summarize(beam, target, Q, E_entries, an_mgcm2=AN_LAYER_MGCM2):
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(target)
    f = At / (At + Ap)
    rows = []
    for E0 in E_entries:
        E1, sl = slice_energies(Ap, Zp, At, Zt, E0, an_mgcm2)
        Es = sl.E_mid * f + Q
        rows.append(dict(reaction=f"{beam}+{target}", E_entry=E0, E_after_Ti=E1,
                         E_front=sl.E_in.iloc[0], E_back=sl.E_out.iloc[-1],
                         dE_layer=sl.E_in.iloc[0] - sl.E_out.iloc[-1], E_mid=sl.E_mid.mean(),
                         Estar_front=sl.E_in.iloc[0] * f + Q, Estar_back=sl.E_out.iloc[-1] * f + Q,
                         Estar_mid=Es.mean(), sigmaE_lab_end=sl.sigma_E.iloc[-1],
                         sigmaEstar_end=sl.sigma_E.iloc[-1] * f))
    return pd.DataFrame(rows)


def entry_energy_for_estar(beam, target, Q, Estar_goal, an_mgcm2=AN_LAYER_MGCM2):
    """E_lab at the entrance of the Ti backing that gives E* = Estar_goal at the MIDDLE of the actinide layer (bisection)."""
    lo, hi = 150.0, 400.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        e = summarize(beam, target, Q, [mid], an_mgcm2).Estar_mid.iloc[0]
        lo, hi = (mid, hi) if e < Estar_goal else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scr = pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction")
    print(f"pycatima {catima.catima_info() if hasattr(catima, 'catima_info') else ''}")
    print(f"Target: Ti backing {TI_BACKING_MGCM2} mg/cm² (beam side) + AnO2 with {AN_LAYER_MGCM2} mg/cm² actinide\n")
    allrows = []
    for rxn in ["50Ti+249Bk", "48Ca+249Bk", "50Ti+244Pu"]:
        b, t = rxn.split("+")
        Q = scr.loc[rxn, "Q_med"]
        E40 = entry_energy_for_estar(b, t, Q, 40.0)
        grid = np.round(np.arange(E40 - 15, E40 + 16, 2.5), 1)
        df = summarize(b, t, Q, grid)
        df["Q_med"] = Q
        allrows.append(df)
        df.to_csv(OUT / f"target_eloss_{rxn}.csv", index=False, float_format="%.3f")
        tgt = {g: entry_energy_for_estar(b, t, Q, g) for g in (35, 38, 40, 42, 45)}
        d0 = df.iloc[len(df) // 2]
        print(f"{rxn}: Q_med={Q:.2f} MeV  ΔE(Ti)={d0.E_entry - d0.E_after_Ti:.2f} MeV  "
              f"ΔE(actinide layer)={d0.dE_layer:.2f} MeV  ⇒ E* range in the target={d0.Estar_front - d0.Estar_back:.2f} MeV  "
              f"σ_E*(target exit)={d0.sigmaEstar_end:.2f} MeV")
        print("   entrance E_lab for E*(layer middle) = " +
              ", ".join(f"{g} MeV → {e:.1f}" for g, e in tgt.items()))
    # actinide layer thickness: E* range vs thickness (50Ti+249Bk, E*mid=40)
    b, t = "50Ti", "249Bk"
    Q = scr.loc["50Ti+249Bk", "Q_med"]
    print("\n50Ti+249Bk: E* range (front−back) vs Bk layer thickness, E*(middle)=40 MeV")
    for th in (0.3, 0.4, 0.5, 0.7, 1.0):
        E0 = entry_energy_for_estar(b, t, Q, 40.0, th)
        d = summarize(b, t, Q, [E0], th).iloc[0]
        print(f"   {th:.1f} mg/cm²: E_lab in={E0:.1f}  E* {d.Estar_back:.1f}–{d.Estar_front:.1f} "
              f"(ΔE*={d.Estar_front - d.Estar_back:.2f})  σ_E* straggling={d.sigmaEstar_end:.2f}")
    pd.concat(allrows).to_csv(OUT / "target_eloss_all.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
