"""Fusion-by-diffusion (FBD) fusion probability P_fus, as an alternative P_CN model for the calibration.

Model (Świątecki, Siwek-Wilczyńska & Wilczyński, PRC 71 014602 (2005); l-dependent version of Cap et al.,
PRC 83 054602 (2011); formulas as collected in Hagino, arXiv:1803.02036, Appendix A, and the review of
Cap et al., Eur. Phys. J. A 58 (2022), doi:10.1140/epja/s10050-022-00891-8, arXiv:2210.17214):

  P_fus(l) = ½ erfc √(H(l)/T),     ⟨P_fus⟩ = Σ_{l ≤ l_max} (2l+1) P_fus(l) / (l_max+1)²,
  H(l)     = (E_sp − E_inj) + E_rot,sp(l) − E_rot,inj(l),
  s_inj    = s0 − k (E_cm − B0)            (published hot-fusion fit: s0 = 3.291 fm, k = 0.196 fm/MeV, ±1 fm),
  l_max    from σ_cap = π ƛ² (l_max+1)²   (σ_cap: our CCFULL capture, as in the other P_CN model).

E_inj: macroscopic fission-valley potential of Błocki & Świątecki in the algebraic form of Hagino Eqs. (A1)–(A18)
(relative to the spherical liquid drop), E_sp: the set's fission barrier. Both are referred to the CN ground state
through the set's ground-state shell correction ESh (assumption: macroscopic ground state ≈ sphere; the published
model takes E_sp = M_gs + B_f and computes E_inj from the same algebraic expressions):

  E_sp − E_inj = B_f + ΔB + ESh − V_fiss(s_inj).

For the FRDM95+TF set (B_f = TF − ESh) this is purely macroscopic: TF − V_fiss(s_inj).
Rotational energies with rigid-body moments of inertia (A20, A21); the saddle deformation is not in our tables:
α_sd = √(5/4π) β2_sd with β2_sd = 0.25 (assumption, typical first-saddle elongation of Z = 112–120 nuclei).
T = √(T_sd T_inj), T(s) = √(U(s)/ã(s)), ã(s) from Eq. (A25) without the shell term.
The l-sum is done with Gauss–Legendre nodes in u = (l+½)² (smooth integrand), 8 nodes.

Run (self-test): python -m shesim.pcn_fbd
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import erfc

from . import nuclear_data as nd

TAB = nd.ROOT / "data" / "kewpie_tables"
HBARC = 197.3269804
AMU = nd.AMU_MEV
SET_TABLES = {"FRDM95+MN": ("MollerNix.dat", "MollerFisBar.dat"), "FRDM95+TF": ("MollerNix.dat", "TF_MN.dat"),
              "KTUY+K": ("Koura.dat", "KouraFisBar.dat"), "WS4+BFWS4": ("WS4.dat", "BFWS4.dat")}
BETA2_SD = 0.25
BF_RADIUS = 1.0                      # fm, b_f of Eq. (A21)
S0_PUB, K_PUB = 3.291, 0.196         # hot-fusion s_inj systematics of the 2022 review (Eq. 7)
NGL = 8
GL_X, GL_W = np.polynomial.legendre.leggauss(NGL)
_CACHE = {}


def _tables(st):
    if st not in _CACHE:
        mt, fb = SET_TABLES[st]
        m = pd.read_csv(TAB / "MassTab" / mt, sep=r"\s+", comment="/", header=None, usecols=[0, 1, 2, 3],
                        names=["Z", "A", "M", "ESh"])
        if (TAB / "FissBar" / fb).exists():
            b = pd.read_csv(TAB / "FissBar" / fb, sep=r"\s+", comment="/", header=None, names=["Z", "A", "Bf"])
        else:                                    # TF_MN.dat is generated on the compute host; same formula here
            from .run_kewpie2 import tf_barrier
            b = m[m.Z >= 70].copy()
            b["Bf"] = tf_barrier(b.A.values, b.Z.values) - b.ESh.values
            b = b[["Z", "A", "Bf"]]
        _CACHE[st] = (m.drop_duplicates(["Z", "A"], keep="last").set_index(["Z", "A"]),
                      b.drop_duplicates(["Z", "A"], keep="last").set_index(["Z", "A"]).Bf)
    return _CACHE[st]


def macro_coeffs(Zp, Ap, Zt, At):
    """Coefficients of the fission-valley potential (Hagino Eqs. A1–A18)."""
    A, Z = Ap + At, Zp + Zt
    I = (A - 2 * Z) / A
    R = 1.155 * A ** (1 / 3)
    Es = 17.9439 * (1 - 1.7826 * I * I) * A ** (2 / 3)
    x = (Z * Z / A) / (50.883 * (1 - 1.7826 * I * I))
    Rp, Rt = 1.155 * Ap ** (1 / 3), 1.155 * At ** (1 / 3)
    D = ((Rp - Rt) / (Rp + Rt)) ** 2
    y = 1 - x
    a = (-0.00564 - 0.01936 * np.exp(-D / 0.02240)) + (0.05122 + 0.11931 * np.exp(-D / 0.03800)) * y \
        + (-0.07424 + 0.95959 * D) * y * y
    b = (-0.06080 + 1.137825 * D - 10.7077 * D * D) + (0.27691 - 2.93119 * D + 12.60944 * D * D) * y \
        + (-0.02398 - 1.14854 * D) * y * y
    c = (-0.02722 + 0.2231 * D) + (0.02050 + 0.32122 * D) * y + (0.03843 + 1.03731 * D) * y * y
    S0 = (2 * R - 2 * (Rp + Rt)) / R
    return dict(A=A, Z=Z, R=R, Es=Es, x=x, D=D, a=a, b=b, c=c, S0=S0, Rp=Rp, Rt=Rt)


def v_fiss(s, m):
    """Macroscopic potential (MeV) along the fission valley vs surface separation s (fm), relative to the sphere."""
    s = np.asarray(s, float)
    q = s / m["R"]
    a, b, c, S0 = m["a"], m["b"], m["c"], m["S0"]
    out = m["Es"] * (a + b * q + c * q * q)
    t = q - S0
    inner = m["Es"] * ((b / S0 + 3 * a / S0 ** 2) * t ** 2 + (b / S0 ** 2 + 2 * a / S0 ** 3) * t ** 3)
    return np.where(s >= 0, out, inner)


def level_a(A, alpha):
    """Shape-dependent level-density parameter ã (MeV⁻¹), Eq. (A25)–(A27)."""
    BS = 1 + (0.6416 * alpha - 0.1421 * alpha ** 2) ** 2
    BK = 1 + (0.6542 * alpha - 0.0483 * alpha ** 2) ** 2
    return 0.0696 * A + 0.1801 * A ** (2 / 3) * BS + 0.1644 * A ** (1 / 3) * BK


def pairing(Z, A):
    N = A - Z
    return 21 / np.sqrt(A) if (Z % 2 == 0 and N % 2 == 0) else (0.0 if (Z % 2 and N % 2) else 10.5 / np.sqrt(A))


def statics(rx, st, B0=None):
    """Static FBD quantities of one reaction for one mass/barrier set (floats; NaN if the CN is not in the tables)."""
    beam, tgt = rx.split("+")
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(tgt)
    m = macro_coeffs(Zp, Ap, Zt, At)
    A, Z = m["A"], m["Z"]
    mt, bf = _tables(st)
    z = Zp * Zt / (Ap ** (1 / 3) + At ** (1 / 3))
    mu = Ap * At / A * AMU
    asd = np.sqrt(5 / (4 * np.pi)) * BETA2_SD
    M = A * AMU
    return dict(m, Bf=float(bf.get((Z, A), np.nan)), ESh=float(mt.ESh.get((Z, A), np.nan)),
                B0=B0 if B0 is not None else 0.853315 * z + 0.0011695 * z ** 2 - 0.000001544 * z ** 3,
                mu=mu, Mp=Ap * AMU, Mt=At * AMU,
                J_sd=0.2 * M * m["R"] ** 2 * ((1 + asd) ** 2 + 1 / (1 + asd)) + 2 * M * BF_RADIUS ** 2,
                a_sd=level_a(A, asd), Epair=pairing(Z, A))


def stack(rows):
    """List of statics dicts → dict of arrays (one entry per element)."""
    return {k: np.array([r[k] for r in rows], float) for k in rows[0]}


def pfus(S, Ecm, Estar, sigma_cap_mb, s0, k, dB=0.0):
    """⟨P_fus⟩ for elements with statics S (dict of arrays (m,) or floats) at Ecm, Estar, σ_cap (m,).
    s0, k: scalars or (n, 1); dB: scalar, (m,) or (n, m). Returns an array broadcast to (n, m) or (m,)."""
    Ecm, Estar, sc = (np.asarray(v, float) for v in (Ecm, Estar, sigma_cap_mb))
    s0, k, dB = (np.asarray(v, float) for v in (s0, k, dB))
    sinj = s0 - k * (Ecm - S["B0"])
    Vinj = v_fiss(sinj, S)
    H0 = S["Bf"] + dB + S["ESh"] - Vinj
    r = S["Rp"] + S["Rt"] + sinj
    J_inj = S["mu"] * r ** 2 + 0.4 * S["Mp"] * S["Rp"] ** 2 + 0.4 * S["Mt"] * S["Rt"] ** 2
    lam2 = HBARC ** 2 / (2 * S["mu"] * Ecm)                                             # ƛ² (fm²)
    L2 = np.clip(sc * 0.1 / (np.pi * lam2), 0.25 + 1e-9, None)                           # (l_max+1)²
    tot = 0.0
    for x, w in zip(GL_X, GL_W):                       # Gauss–Legendre in u = (l+½)² ∈ [¼, (l_max+1)²]
        ll1 = 0.25 + (L2 - 0.25) * (x + 1) / 2 - 0.25                                    # l(l+1)
        Er_sd = ll1 * HBARC ** 2 / (2 * S["J_sd"])
        Er_inj = ll1 * HBARC ** 2 / (2 * J_inj)
        H = np.clip(H0 + Er_sd - Er_inj, 0.0, None)
        U_sd = Estar - (S["Bf"] + dB) - Er_sd - S["Epair"]
        U_inj = Estar - (Vinj - S["ESh"]) - Er_inj - S["Epair"]
        T = np.sqrt(np.sqrt(np.clip(U_sd, 0.01, None) / S["a_sd"])
                    * np.sqrt(np.clip(U_inj, 0.01, None) / level_a(S["A"], (sinj / S["R"] - S["S0"]) / 2)))
        tot = tot + w * 0.5 * erfc(np.sqrt(H / T))
    return tot / 2                                     # Σ w (L2−¼)/2 · P / (L2 − ¼)


class FBD:
    """One reaction and set; p_fus() vectorised over energies (nE,) and draws (n,) → (n, nE)."""

    def __init__(self, rx, st, B0=None):
        self.S = statics(rx, st, B0)
        self.Bf, self.ESh, self.B0, self.m = self.S["Bf"], self.S["ESh"], self.S["B0"], self.S

    def p_fus(self, Ecm, Estar, sigma_cap_mb, s0, k, dB=0.0):
        Ecm, Estar, sc = (np.atleast_1d(np.asarray(v, float))[None, :] for v in (Ecm, Estar, sigma_cap_mb))
        s0, k, dB = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (s0, k, dB))
        return pfus(self.S, Ecm, Estar, sc, s0, k, dB)


def _selftest():
    # 1) cold fusion check: 50Ti+208Pb at s_inj = 0, l = 0; the review's Fig. 6 shows H(l=0) between 3 and 4 MeV
    m = macro_coeffs(22, 50, 82, 208)
    q_sd = -m["b"] / (2 * m["c"])
    Vsd = m["Es"] * (m["a"] - m["b"] ** 2 / (4 * m["c"]))
    print(f"50Ti+208Pb: x={m['x']:.3f} D={m['D']:.4f} parabola saddle s/R={q_sd:.3f} (S0={m['S0']:.3f}) "
          f"V_sd={Vsd:.2f} MeV, V(0)={float(v_fiss(0.0, m)):.2f} → H(l=0, s_inj=0) = {Vsd - float(v_fiss(0.0, m)):.2f} MeV")
    # 2) hot fusion: 48Ca + actinides at E_cm − B0 = 5 MeV with the published s_inj systematics
    from .calibrate import load_data, set_config
    set_config("v2", "kewpie", "gp")
    cap, scr, _, _ = load_data(False)
    from .combine_xs import interp_cap
    for rx in ["48Ca+242Pu", "48Ca+244Pu", "48Ca+243Am", "48Ca+248Cm", "48Ca+249Bk", "48Ca+249Cf", "50Ti+244Pu",
               "54Cr+238U", "50Ti+249Bk", "54Cr+248Cm"]:
        if rx not in scr.index:
            continue
        for st in ["FRDM95+TF", "WS4+BFWS4"]:
            f = FBD(rx, st, B0=scr.loc[rx, "B0_SW"])
            Q = scr.loc[rx, "Qk_" + st]
            Es = np.array([35.0, 40.0, 45.0])
            Ecm = Es - Q
            sc = interp_cap(cap, rx, "rot6_p2", Ecm)
            p = f.p_fus(Ecm, Es, sc, S0_PUB, K_PUB)[0]
            sinj = S0_PUB - K_PUB * (Ecm - f.B0)
            print(f"{rx:11s} {st:10s} Bf={f.Bf:5.2f} ESh={f.ESh:6.2f} E-B0={Ecm[1] - f.B0:5.1f} "
                  f"s_inj={sinj[1]:4.2f} H0={f.Bf + f.ESh - float(v_fiss(sinj[1], f.m)):5.2f}  "
                  f"<P_fus>(E*=35,40,45) = " + " ".join(f"{v:.1e}" for v in p))


if __name__ == "__main__":
    _selftest()
