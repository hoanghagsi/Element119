"""Kinematic screening of beam A + target B -> compound nucleus C (no cross sections).

For each pair: Z1Z2, mass asymmetry, mean fissility x_m, Q (for each mass table),
Bass80 barrier and Siwek-Wilczyńska B0 barrier, E* at the barrier, E_lab for E*=35/40/45 MeV,
xn products (2n..5n) with a known/new flag, Qα and T1/2(α, UDL) of the products, <Bf - Sn> along the cascade.

Run:  python -m shesim.reaction_screen
Ra:    results/screen/reaction_screen.csv, results/screen/products.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import nuclear_data as nd

BEAMS = ["48Ca", "50Ti", "51V", "54Cr", "55Mn", "58Fe", "64Ni"]
TARGETS = {  # name: (available?, note)
    "238U": (True, "plentiful"), "237Np": (True, "plentiful"), "239Pu": (True, "plentiful"),
    "240Pu": (True, "plentiful"), "242Pu": (True, "plentiful"),
    "244Pu": (True, "ORNL/Russia, tens of mg"), "243Am": (True, "plentiful"), "245Cm": (True, "mg"),
    "248Cm": (True, "ORNL, tens of mg, T1/2 3.5e5 y"), "249Bk": (True, "HFIR/NIIAR, T1/2 330 d -> 249Cf"),
    "249Cf": (True, "ORNL, mg"), "250Cf": (True, "only in mixed Cf (13%)"),
    "251Cf": (True, "only in mixed Cf (36%), ~4 mg (2015)"), "254Es": (False, "only ~µg per 2 years"),
}
MASS_MODELS = ["WS4", "WS4+RBF", "FRDM2012", "FRDM1995", "KTUY05", "HFB-31", "BSkG3"]
CONSISTENT_SETS = {  # consistent (mass table, barrier table) pairs for Bf - Sn
    "WS4": ("WS4", "WS4"), "FRDM": ("FRDM1995", "FRDM(KEWPIE2)"), "KTUY": ("KTUY05", "KTUY(KEWPIE2)"),
    "BSkG3": ("BSkG3", "BSkG3"),
}


# ----------------------------------------------------------------------------- barriers
def bass80_barrier(Z1, A1, Z2, A2):
    """Bass 1980 barrier: V = 1.44 Z1Z2/r - R1R2/(R1+R2) / (A e^{s/d1} + B e^{s/d2}). Returns (B, R_B)."""
    R1 = 1.16 * A1 ** (1 / 3) - 1.39 * A1 ** (-1 / 3)
    R2 = 1.16 * A2 ** (1 / 3) - 1.39 * A2 ** (-1 / 3)
    r = np.linspace(R1 + R2, R1 + R2 + 8.0, 4001)
    s = r - R1 - R2
    V = 1.43996 * Z1 * Z2 / r - (R1 * R2 / (R1 + R2)) / (0.030 * np.exp(s / 3.30) + 0.0061 * np.exp(s / 0.65))
    i = int(np.argmax(V))
    return float(V[i]), float(r[i])


def sw_barrier(Z1, A1, Z2, A2):
    """Empirical B0 (Siwek-Wilczyńska & Wilczyński PRC 69 024611 (2004)), used in fusion-by-diffusion."""
    z = Z1 * Z2 / (A1 ** (1 / 3) + A2 ** (1 / 3))
    return 0.853315 * z + 0.0011695 * z ** 2 - 0.000001544 * z ** 3


def mean_fissility(Z1, A1, Z2, A2):
    """x_m = 0.75 x_eff + 0.25 x_CN (Świątecki; Itkis et al.)."""
    Z, A = Z1 + Z2, A1 + A2
    I = (A - 2 * Z) / A
    crit = 50.883 * (1 - 1.7826 * I ** 2)
    zeff = 4 * Z1 * Z2 / (A1 ** (1 / 3) * A2 ** (1 / 3) * (A1 ** (1 / 3) + A2 ** (1 / 3)))
    return 0.75 * zeff / crit + 0.25 * (Z * Z / A) / crit


# ----------------------------------------------------------------------------- products
def cascade_bf_minus_sn(Z, Acn, x, mass_model, bar_model):
    vals = []
    for A in range(Acn, Acn - x, -1):
        bf = nd.fission_barrier(Z, A, bar_model)
        sn = nd.mass_excess(Z, A - 1, mass_model) + nd.ME_N - nd.mass_excess(Z, A, mass_model)
        vals.append(bf - sn)
    return float(np.mean(vals)) if all(np.isfinite(vals)) else np.nan


def product_rows(Z, Acn):
    rows = []
    for x in range(2, 6):
        A = Acn - x
        qa = [nd.Q_alpha(Z, A, m) for m in MASS_MODELS]
        qa = np.array([q for q in qa if np.isfinite(q)])
        qa_d = [nd.Q_alpha(Z - 2, A - 4, m) for m in MASS_MODELS]
        qa_d = np.array([q for q in qa_d if np.isfinite(q)])
        q_med = float(np.median(qa)) if qa.size else np.nan
        row = dict(Z=Z, A=A, N=A - Z, channel=f"{x}n", known=nd.is_known(Z, A),
                   daughter=f"{A - 4}{nd.symbol(Z - 2)}", daughter_known=nd.is_known(Z - 2, A - 4),
                   granddaughter=f"{A - 8}{nd.symbol(Z - 4)}", granddaughter_known=nd.is_known(Z - 4, A - 8),
                   Qa_med=q_med, Qa_min=float(qa.min()) if qa.size else np.nan,
                   Qa_max=float(qa.max()) if qa.size else np.nan,
                   log10T_UDL=nd.udl_log10_t_alpha(Z, A, q_med),
                   log10T_UDL_hiQ=nd.udl_log10_t_alpha(Z, A, float(qa.max())) if qa.size else np.nan,
                   log10T_UDL_loQ=nd.udl_log10_t_alpha(Z, A, float(qa.min())) if qa.size else np.nan,
                   Qa_daughter_med=float(np.median(qa_d)) if qa_d.size else np.nan)
        nb = nd.load_nubase()
        row["T12_nubase_s"] = float(nb.loc[(Z, A), "T12_s"]) if (Z, A) in nb.index else np.nan
        for tag, (mm, bm) in CONSISTENT_SETS.items():
            row[f"BfSn_{tag}"] = cascade_bf_minus_sn(Z, A + x, x, mm, bm)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- screening
def screen(min_zcn=112):
    recs, prods = [], []
    for b in BEAMS:
        Z1, A1 = nd.parse_nuclide(b)
        for t, (avail, note) in TARGETS.items():
            Z2, A2 = nd.parse_nuclide(t)
            Z, A = Z1 + Z2, A1 + A2
            if Z < min_zcn:
                continue
            mb, mt = nd.mass_excess(Z1, A1), nd.mass_excess(Z2, A2)
            Q = {m: mb + mt - nd.mass_excess(Z, A, m) for m in MASS_MODELS}
            Qv = np.array([q for q in Q.values() if np.isfinite(q)])
            Qmed = float(np.median(Qv))
            Bb, Rb = bass80_barrier(Z1, A1, Z2, A2)
            B0 = sw_barrier(Z1, A1, Z2, A2)
            lab = (A1 + A2) / A2
            rec = dict(reaction=f"{b}+{t}", beam=b, target=t, target_available=avail, target_note=note,
                       CN=f"{A}{nd.symbol(Z)}", Z_CN=Z, A_CN=A, N_CN=A - Z, Z1Z2=Z1 * Z2,
                       eta=(A2 - A1) / (A1 + A2), x_m=mean_fissility(Z1, A1, Z2, A2),
                       Q_med=Qmed, Q_min=float(Qv.min()), Q_max=float(Qv.max()), Q_spread=float(Qv.max() - Qv.min()),
                       B_Bass=Bb, B0_SW=B0, Estar_Bass=Bb + Qmed, Estar_B0=B0 + Qmed,
                       Elab_Bass=Bb * lab, Elab_B0=B0 * lab)
            for es in (35, 40, 45):
                rec[f"Elab_E{es}"] = (es - Qmed) * lab
            rec.update({f"Q_{m}": v for m, v in Q.items()})
            recs.append(rec)
            for p in product_rows(Z, A):
                p.update(reaction=rec["reaction"], CN=rec["CN"])
                prods.append(p)
    return pd.DataFrame(recs), pd.DataFrame(prods)


def main():
    out = nd.ROOT / "results" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    r, p = screen()
    r.to_csv(out / "reaction_screen.csv", index=False, float_format="%.3f")
    p.to_csv(out / "products.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    cols = ["reaction", "CN", "N_CN", "Z1Z2", "eta", "x_m", "Q_med", "Q_spread", "B_Bass", "B0_SW",
            "Estar_Bass", "Estar_B0", "Elab_B0", "Elab_E40"]
    sel = r[r.Z_CN >= 114].sort_values(["Z_CN", "Z1Z2"])
    print(sel[cols].round(2).to_string(index=False))
    return r, p


if __name__ == "__main__":
    main()
