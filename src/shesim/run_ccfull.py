"""σ_capture(E) from CCFULL (coupled channels, incoming-wave boundary condition inside the pocket) for SHE reactions.

Model:
  * Woods-Saxon nuclear potential with Akyüz-Winther (AW) parameters:
      R_i = 1.20 A_i^{1/3} − 0.09 fm,  1/a = 1.17[1 + 0.53(A1^{-1/3}+A2^{-1/3})] fm⁻¹,
      V0 = 16π γ a R1R2/(R1+R2),  γ = 0.95[1 − 1.8 I1 I2] MeV/fm².
  * Variant "B0": R0 shifted so that the uncoupled barrier equals the empirical Świątecki–Siwek-Wilczyńska B0.
  * Deformed target: rotational band 0+,2+,...,(2N)+ with β2, β4 from FRDM2012 and the measured E(2+).
  * Projectile (optional): one 2+ vibrational phonon.
CCFULL computes the absorbed flux through the barrier, i.e. σ_cap (capture), WITHOUT P_CN.

Run:  python -m shesim.run_ccfull [--quick]   (needs the CCFULL executable, see scripts/fetch_external.py)
Out:  results/physics/ccfull/<reaction>__<variant>/{ccfull.inp,cross.dat,spin.dat,OUTPUT}
      results/physics/ccfull_capture.csv (combined)
"""
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from . import nuclear_data as nd

E2C = 1.439964                     # e²  (MeV·fm)
OUT = nd.ROOT / "results" / "physics" / "ccfull"
EXE = nd.ROOT / "tools" / "ccfull" / "build" / "ccfull"

# Measured E(2+) of the targets (MeV). Odd targets use a neighbouring even-even nucleus (noted).
E2_TARGET = {"238U": 0.0449, "242Pu": 0.0445, "244Pu": 0.0442, "243Am": 0.0442,   # 243Am: from 244Pu
             "248Cm": 0.0434, "249Bk": 0.0430,                                     # 249Bk: between 248Cm/250Cf
             "249Cf": 0.0427, "250Cf": 0.0427, "251Cf": 0.0427,
             # odd/extra targets: even-even neighbours (237Np: 236U/238Pu; 239Pu: 238Pu/240Pu; 245Cm: 244/246Cm;
             # 254Es: 254Cf/254Fm). σ_cap is insensitive to E(2+) at the 10 % level of these approximations.
             "237Np": 0.0446, "239Pu": 0.0435, "240Pu": 0.0428, "245Cm": 0.0429, "254Es": 0.0440}
# Projectiles: 2+ (MeV) and β2 from B(E2) (Raman et al., ADNDT 78 (2001) 1)
# Odd projectiles take an even-even isotone/isotope neighbour: 51V (N=28) ← 50Ti; 55Mn (N=30) ← 54Cr/56Fe.
PROJ_2P = {"48Ca": (3.832, 0.101), "50Ti": (1.554, 0.166), "54Cr": (0.835, 0.250),
           "51V": (1.554, 0.166), "55Mn": (0.84, 0.245), "58Fe": (0.811, 0.258), "64Ni": (1.346, 0.179)}


def aw_potential(A1, Z1, A2, Z2):
    R1 = 1.20 * A1 ** (1 / 3) - 0.09
    R2 = 1.20 * A2 ** (1 / 3) - 0.09
    a = 1.0 / (1.17 * (1 + 0.53 * (A1 ** (-1 / 3) + A2 ** (-1 / 3))))
    I1, I2 = (A1 - 2 * Z1) / A1, (A2 - 2 * Z2) / A2
    gam = 0.95 * (1 - 1.8 * I1 * I2)
    V0 = 16 * np.pi * gam * a * R1 * R2 / (R1 + R2)
    return V0, R1 + R2, a


def vtot(r, V0, R0, a, Z1Z2, L=0, mu=None):
    v = Z1Z2 * E2C / r - V0 / (1 + np.exp((r - R0) / a))
    if L and mu:
        v += 20.901 * L * (L + 1) / (mu * r ** 2)  # ħ²c²/(2·931.494 MeV) = 20.901 MeV·fm²
    return v


def barrier(V0, R0, a, Z1Z2):
    res = minimize_scalar(lambda r: -vtot(r, V0, R0, a, Z1Z2), bounds=(R0 - 3, R0 + 5), method="bounded")
    rb = res.x
    h = 1e-3
    d2 = (vtot(rb + h, V0, R0, a, Z1Z2) - 2 * vtot(rb, V0, R0, a, Z1Z2) + vtot(rb - h, V0, R0, a, Z1Z2)) / h ** 2
    return -res.fun, rb, d2


def l_crit(V0, R0, a, Z1Z2, mu, rb, lmax=200):
    """Largest L that still has a pocket (local minimum inside the barrier). CCFULL truncates the partial-wave sum here."""
    r = np.linspace(max(rb - 6, 3.0), rb + 4, 4000)
    for L in range(lmax):
        v = vtot(r, V0, R0, a, Z1Z2, L, mu)
        dv = np.diff(v)
        if not np.any((dv[:-1] < 0) & (dv[1:] >= 0)):
            return L - 1
    return lmax


def pocket(V0, R0, a, Z1Z2, rb):
    res = minimize_scalar(lambda r: vtot(r, V0, R0, a, Z1Z2), bounds=(max(rb - 5, 2.0), rb - 0.2), method="bounded")
    return res.fun, res.x


@dataclass
class Variant:
    name: str
    pot: str = "AW"            # AW | B0
    nrot: int = 6              # number of target rotational levels (0 ⇒ no target coupling)
    proj2p: bool = False       # couple the projectile 2+ phonon
    beta4: bool = True
    extra: dict = field(default_factory=dict)


VARIANTS = [
    Variant("noCC", nrot=0),
    Variant("rot4", nrot=4), Variant("rot6", nrot=6), Variant("rot8", nrot=8),
    Variant("rot6_nob4", nrot=6, beta4=False),
    Variant("rot6_p2", nrot=6, proj2p=True),
    Variant("B0_rot6_p2", pot="B0", nrot=6, proj2p=True),
]


def setup(rxn: str, v: Variant, emin_rel=-18.0, emax_rel=35.0, de=1.0):
    beam, tgt = rxn.split("+")
    Z1, A1 = nd.parse_nuclide(beam)
    Z2, A2 = nd.parse_nuclide(tgt)
    Z1Z2 = Z1 * Z2
    V0, R0, a = aw_potential(A1, Z1, A2, Z2)
    if v.pot == "B0":
        z = Z1Z2 / (A1 ** (1 / 3) + A2 ** (1 / 3))
        B0 = 0.853315 * z + 0.0011695 * z ** 2 - 1.544e-6 * z ** 3
        dR = brentq(lambda d: barrier(V0, R0 + d, a, Z1Z2)[0] - B0, -2.0, 2.0)
        R0 = R0 + dR
    Vb, Rb, d2 = barrier(V0, R0, a, Z1Z2)
    mu = A1 * A2 / (A1 + A2)
    hw = 197.327 * np.sqrt(-d2 / (mu * 931.494))
    Vp, rp = pocket(V0, R0, a, Z1Z2, Rb)
    Lcr = l_crit(V0, R0, a, Z1Z2, A1 * A2 / (A1 + A2), Rb)
    frdm = nd.load_frdm2012().set_index(["Z", "A"])
    b2 = float(frdm.loc[(Z2, A2), "beta2"])
    b4 = float(frdm.loc[(Z2, A2), "beta4"]) if v.beta4 else 0.0
    E2p, b2p = PROJ_2P[beam]
    r0sum = A1 ** (1 / 3) + A2 ** (1 / 3)
    emin = round(Vb + emin_rel)
    emax = round(Vb + emax_rel)
    lines = [
        f"{A1}.,{Z1}.,{A2}.,{Z2}.",
        f"1.2,{0 if v.proj2p else -1},1.2,{1 if v.nrot > 0 else -1}",
        f"{E2_TARGET[tgt]},{b2},{b4},{max(v.nrot, 1)}",
        "0.,0.,3,0",
        f"{E2p},{b2p},2,1",
        "0,0.,0.3",
        f"{V0:.4f},{R0 / r0sum:.5f},{a:.4f}",
        f"{emin:.1f},{emax:.1f},{de}",
        "50,0.05",
    ]
    meta = dict(reaction=rxn, variant=v.name, Z1Z2=Z1Z2, V0=V0, R0=R0, a=a, Vb=Vb, Rb=Rb, hw=hw,
                V_pocket=Vp, r_pocket=rp, L_crit=Lcr, beta2_t=b2, beta4_t=b4, E2_t=E2_TARGET[tgt], nrot=v.nrot,
                proj2p=v.proj2p, E2_p=E2p, beta2_p=b2p, mu=mu)
    return "\n".join(lines) + "\n", meta


def run_one(rxn: str, v: Variant, **kw):
    inp, meta = setup(rxn, v, **kw)
    d = OUT / f"{rxn}__{v.name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ccfull.inp").write_text(inp)
    with open(d / "stdout.txt", "w") as fo:
        subprocess.run(f"yes n | head -200 | {EXE}", shell=True, cwd=d, stdout=fo, stderr=subprocess.STDOUT,
                       check=False)
    cs = np.loadtxt(d / "cross.dat", ndmin=2)
    sp = np.loadtxt(d / "spin.dat", ndmin=2)
    df = pd.DataFrame({"Ecm": cs[:, 0], "sigma_cap_mb": cs[:, 1], "L_mean": sp[:, 1]})
    for k, val in meta.items():
        df[k] = val
    warn = "Shallow potential" in (d / "stdout.txt").read_text(errors="ignore")
    df["shallow_warning"] = warn
    return df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reactions", default=",".join(nd.PHYS_REACTIONS))
    ap.add_argument("-j", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rxns = args.reactions.split(",")
    jobs = []
    for rxn in rxns:
        vs = VARIANTS if rxn == "50Ti+249Bk" else [x for x in VARIANTS if x.name in ("rot6_p2", "B0_rot6_p2", "noCC")]
        if args.quick:
            vs = [x for x in vs if x.name in ("noCC", "rot6_p2")]
        jobs += [(rxn, v) for v in vs]
    with ThreadPoolExecutor(args.j) as ex:
        res = list(ex.map(lambda jv: run_one(*jv), jobs))
    all_df = pd.concat([r[0] for r in res], ignore_index=True)
    all_df.to_csv(nd.ROOT / "results" / "physics" / "ccfull_capture.csv", index=False, float_format="%.6g")
    meta = pd.DataFrame([r[1] for r in res])
    meta.to_csv(nd.ROOT / "results" / "physics" / "ccfull_meta.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(meta[["reaction", "variant", "V0", "R0", "a", "Vb", "Rb", "hw", "V_pocket", "L_crit", "beta2_t", "beta4_t"]]
          .round(3).to_string(index=False))
    print()
    # σ_cap table at a few typical E* for Ti+Bk
    t = all_df[all_df.reaction == "50Ti+249Bk"].pivot_table(index="Ecm", columns="variant", values="sigma_cap_mb")
    print("50Ti+249Bk σ_cap (mb) theo E_cm:")
    print(t.iloc[::3].round(3).to_string())
    if all_df.shallow_warning.any():
        print("\nWARNING: 'Shallow potential' in:", all_df[all_df.shallow_warning][["reaction", "variant"]]
              .drop_duplicates().values.tolist())


if __name__ == "__main__":
    main()
