"""Ground-state spin and parity of odd and odd-odd heavy nuclei from a deformed Woods-Saxon potential.

Model
  * Single-particle Hamiltonian H = T + V_c + V_so (+ V_Coul for protons), axially and reflection symmetric:
      V_c  = -V0 (1 ± κ I) / (1 + exp(d/a)),   I = (N-Z)/A, + for protons, - for neutrons,
      V_so = -(1/ħ) (∇W × p)·σ,   W = λ (ħ/2μc)² V0 (1 ± κ I) / (1 + exp(d_so/a_so)) (μ = m (A-1)/A),
      d = distance to the surface R(θ) = c R0 [1 + Σ_{λ=2,4,6} β_λ Y_λ0(θ)] (first-order normal distance),
      V_Coul = potential of a uniformly charged sharp-surface body of charge (Z-1)e and the same shape (radius
      parameter r0 of the proton potential), by multipole expansion up to L = 16.
    Parameter set "universal" (S. Ćwiok et al., Comput. Phys. Commun. 46, 379 (1987)): V0 = 49.6 MeV, κ = 0.86;
    neutrons r0 = 1.347 fm, λ = 35.0, r0_so = 1.31 fm; protons r0 = 1.275 fm, λ = 36.0, r0_so = 1.32 fm;
    a = a_so = 0.70 fm.
  * Diagonalisation in an axially deformed harmonic-oscillator basis |n_z n_ρ Λ Σ> with N = n_z + 2n_ρ + |Λ| ≤ N_max,
    separately for each Ω = Λ + Σ > 0 and parity (-1)^(n_z + Λ). T = H_HO - V_HO; all other matrix elements by
    Gauss-Legendre quadrature in (ρ, z).
  * Pairing: BCS with a constant gap Δ (default 12/√A MeV) for the even core; the ground state of an odd nucleus is
    the one-quasiparticle state of lowest E = sqrt((e-λ)² + Δ²) (the orbital closest to the Fermi level). For
    odd-odd nuclei the lowest proton ⊗ neutron pair is coupled with the Gallagher-Moszkowski rule: spins parallel
    (Ω_p - Λ_p = Ω_n - Λ_n) gives K = Ω_p + Ω_n, antiparallel gives K = |Ω_p - Ω_n|; J = K (K = 0: J = 0 or 1).
  * Each level is labelled with its asymptotic Nilsson label Ω^π[N n_z Λ] from its largest basis component.

The model does not include the rotational (Coriolis) decoupling of K = 1/2 bands, octupole or triaxial shapes, or the
residual proton-neutron interaction beyond the GM rule; the labels of states within ~0.2 MeV of the ground state are
therefore not reliable, and the module reports them as alternatives.

Run:  python -m shesim.spin_ws [--nmax 16]
Out:  results/spin/{validation.csv, validation_summary.csv, chain_spins.csv, chain_levels.csv}
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_genlaguerre, gammaln

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "spin"

HBARC = 197.3269804          # MeV fm
M_N = 938.9187               # MeV, mean nucleon mass
E2 = 1.439964547             # MeV fm, e²/(4π ε0)
HB2M = HBARC ** 2 / (2 * M_N)  # ħ²/2m, MeV fm²

UNIVERSAL = dict(V0=49.6, kappa=0.86,
                 n=dict(r0=1.347, a=0.70, lam=35.0, r0so=1.31, aso=0.70),
                 p=dict(r0=1.275, a=0.70, lam=36.0, r0so=1.32, aso=0.70))


def y_l0(l, x):
    """Y_l0 as a function of x = cos θ."""
    from scipy.special import eval_legendre
    return math.sqrt((2 * l + 1) / (4 * math.pi)) * eval_legendre(l, x)


@dataclass(frozen=True)
class Shape:
    b2: float = 0.0
    b4: float = 0.0
    b6: float = 0.0

    def r_unit(self, x):
        """R(θ)/R0 before volume normalisation; x = cos θ."""
        return 1 + self.b2 * y_l0(2, x) + self.b4 * y_l0(4, x) + self.b6 * y_l0(6, x)

    @property
    def cvol(self):
        x, w = leggauss(96)
        return (2.0 / np.sum(w * self.r_unit(x) ** 3)) ** (1 / 3)      # (1/3)∫R³dΩ = 4π/3 R0³

    def radius(self, R0, theta):
        return R0 * self.cvol * self.r_unit(np.cos(theta))


def surface_distance(shape: Shape, R0, rho, z):
    """First-order normal distance to the surface (negative inside)."""
    r = np.hypot(rho, z)
    th = np.arctan2(rho, z)
    R = shape.radius(R0, th)
    h = 1e-5
    dR = (shape.radius(R0, th + h) - shape.radius(R0, th - h)) / (2 * h)
    return (r - R) / np.sqrt(1 + (dR / R) ** 2)


def woods_saxon(shape, R0, a, rho, z):
    return 1.0 / (1.0 + np.exp(surface_distance(shape, R0, rho, z) / a))


def coulomb(shape: Shape, Rc, Zc, rho, z, lmax=16, nr=400):
    """Potential (MeV) of charge Zc·e uniformly filling the sharp surface R(θ) (radius parameter Rc)."""
    from scipy.special import eval_legendre
    x, w = leggauss(64)
    Rth = Rc * shape.cvol * shape.r_unit(x)                        # surface radius at the nodes x = cos θ
    rho0 = Zc / (4 * np.pi / 3 * Rc ** 3)                           # charge density (units of e / fm³)
    rmax = Rth.max()
    rg = np.linspace(0, rmax, nr + 1)[1:] - rmax / (2 * nr)          # mid-point grid for the radial integrals
    dr = rmax / nr
    r = np.hypot(rho, z)
    cth = np.where(r > 0, z / np.where(r > 0, r, 1), 1.0)
    V = np.zeros_like(r, dtype=float)
    for L in range(0, lmax + 1, 2):
        PL = eval_legendre(L, x)
        inside = (rg[:, None] < Rth[None, :])                        # (nr, nx)
        qL = rho0 * (2 * np.pi) * (inside * PL[None, :] * w[None, :]).sum(1)  # ∫ρ P_L dΩ at each r'
        a_in = np.cumsum(qL * rg ** (L + 2)) * dr                    # ∫_0^r ρ_L r'^(L+2) dr'
        a_out = (np.cumsum((qL * rg ** (1 - L))[::-1]) * dr)[::-1]   # ∫_r^∞ ρ_L r'^(1-L) dr'
        Ain = np.interp(r, rg, a_in, left=0.0, right=a_in[-1])
        Aout = np.interp(r, rg, a_out, left=a_out[0], right=0.0)
        rs = np.maximum(r, 1e-9)
        VL = Ain * rs ** (-L - 1) + Aout * rs ** L
        V += E2 * VL * eval_legendre(L, cth)
    return V


# ----------------------------------------------------------------------------- oscillator basis
def hermite_functions(nmax, xi):
    """Normalised Hermite functions ψ_n(ξ) (∫ψ² dξ = 1), n = 0..nmax, and their derivatives."""
    psi = np.zeros((nmax + 2,) + xi.shape)
    psi[0] = np.pi ** -0.25 * np.exp(-xi ** 2 / 2)
    if nmax + 1 >= 1:
        psi[1] = np.sqrt(2) * xi * psi[0]
    for n in range(1, nmax + 1):
        psi[n + 1] = np.sqrt(2 / (n + 1)) * xi * psi[n] - np.sqrt(n / (n + 1)) * psi[n - 1]
    d = np.zeros((nmax + 1,) + xi.shape)
    for n in range(nmax + 1):
        d[n] = -np.sqrt((n + 1) / 2) * psi[n + 1] + (np.sqrt(n / 2) * psi[n - 1] if n > 0 else 0)
    return psi[:nmax + 1], d


def laguerre_function(n, L, rho, b):
    """φ_{nL}(ρ) normalised as ∫ φ² ρ dρ = 1, and dφ/dρ."""
    eta = (rho / b) ** 2
    lnN = 0.5 * (np.log(2.0) + gammaln(n + 1) - gammaln(n + L + 1)) - np.log(b)
    Lg = eval_genlaguerre(n, L, eta)
    dLg = -eval_genlaguerre(n - 1, L + 1, eta) if n > 0 else 0.0
    base = np.exp(lnN + 0.5 * L * np.log(eta) - eta / 2)
    f = base * Lg
    deta = 2 * rho / b ** 2
    df = deta * base * ((L / (2 * eta)) * Lg - 0.5 * Lg + dLg)
    return f, df


@dataclass
class Basis:
    nmax: int
    bz: float
    bp: float
    hwz: float
    hwp: float


def make_basis(A, b2, nmax):
    hw0 = 41.0 * A ** (-1 / 3)
    q = math.exp(1.5 * math.sqrt(5 / (4 * math.pi)) * b2)          # ω⊥/ωz
    hwz = hw0 * q ** (-2 / 3)
    hwp = hw0 * q ** (1 / 3)
    bz = HBARC / math.sqrt(M_N * hwz)
    bp = HBARC / math.sqrt(M_N * hwp)
    return Basis(nmax, bz, bp, hwz, hwp)


def block_states(nmax, two_omega, parity):
    """(nz, nr, Λ, 2Σ) with Λ + Σ = Ω, Λ ≥ 0, nz + 2nr + Λ ≤ nmax, (-1)^(nz+Λ) = parity."""
    out = []
    for s2 in (1, -1):
        L2 = two_omega - s2
        if L2 < 0:
            continue
        Lam = L2 // 2
        for nr in range(0, (nmax - Lam) // 2 + 1):
            for nz in range(0, nmax - Lam - 2 * nr + 1):
                if (-1) ** (nz + Lam) == parity:
                    out.append((nz, nr, Lam, s2))
    return out


@dataclass
class Level:
    e: float
    two_omega: int
    parity: int
    label: str          # asymptotic Nilsson label Ω^π[N nz Λ]
    lam: int            # dominant Λ
    weight: float       # weight of the dominant component
    k: int = 0          # index of the level within its (Ω, π) block (adiabatic connection to the spherical limit)


def spectrum(Z, N, shape: Shape, iso: str, params=UNIVERSAL, nmax=16, nq=(64, 96), emax=10.0):
    """Single-particle levels (e < emax) for neutrons (iso="n") or protons (iso="p")."""
    A = Z + N
    I = (N - Z) / A
    p = params[iso]
    sgn = 1.0 if iso == "p" else -1.0
    V0 = params["V0"] * (1 + sgn * params["kappa"] * I)
    R0, R0so = p["r0"] * A ** (1 / 3), p["r0so"] * A ** (1 / 3)
    mu = M_N * (A - 1) / A
    lam_c2 = p["lam"] * (HBARC / (2 * mu)) ** 2                      # λ (ħ/2μc)², fm²
    B = make_basis(A, shape.b2, nmax)
    # quadrature: ρ in (0, ρmax), z in (-zmax, zmax)
    rmax = max(B.bp, B.bz) * math.sqrt(2 * nmax + 3) + 8.0
    xr, wr = leggauss(nq[0])
    xz, wz = leggauss(nq[1])
    rho = 0.5 * rmax * (xr + 1)
    wrho = 0.5 * rmax * wr * rho                                    # includes the ρ of the volume element
    zz = rmax * xz
    wzz = rmax * wz
    RHO, ZZ = np.meshgrid(rho, zz, indexing="ij")
    W2 = wrho[:, None] * wzz[None, :]
    Vc = -V0 * woods_saxon(shape, R0, p["a"], RHO, ZZ)
    if iso == "p":
        Vc = Vc + coulomb(shape, p["r0"] * A ** (1 / 3), Z - 1, RHO, ZZ)
    Vho = 0.5 * M_N / HBARC ** 2 * (B.hwp ** 2 * RHO ** 2 + B.hwz ** 2 * ZZ ** 2)
    h = 1e-3
    # W = λ(ħ/2μc)² V_c,so (< 0, rising outward); V_so = -(1/ħ)(∇W × p)·σ = i (∇W × ∇)·σ
    Wf = lambda r_, z_: -lam_c2 * V0 * woods_saxon(shape, R0so, p["aso"], r_, z_)   # noqa: E731
    Wr = (Wf(RHO + h, ZZ) - Wf(np.maximum(RHO - h, 1e-9), ZZ)) / (RHO + h - np.maximum(RHO - h, 1e-9))
    Wz = (Wf(RHO, ZZ + h) - Wf(RHO, ZZ - h)) / (2 * h)
    hz, dhz = hermite_functions(nmax, zz / B.bz)
    hz, dhz = hz / math.sqrt(B.bz), dhz / B.bz ** 1.5
    cache = {}

    def radial(nr, L):
        k = (nr, L)
        if k not in cache:
            cache[k] = laguerre_function(nr, L, rho, B.bp)
        return cache[k]

    levels = []
    for two_omega in range(1, 2 * nmax + 3, 2):
        for par in (1, -1):
            st = block_states(nmax, two_omega, par)
            if not st:
                continue
            n = len(st)
            F = np.empty((n,) + RHO.shape)
            dFr = np.empty_like(F)
            dFz = np.empty_like(F)
            for i, (nz, nr, L, s2) in enumerate(st):
                fr, dfr = radial(nr, L)
                F[i] = fr[:, None] * hz[nz][None, :]
                dFr[i] = dfr[:, None] * hz[nz][None, :]
                dFz[i] = fr[:, None] * dhz[nz][None, :]
            Fw = (F * W2).reshape(n, -1)
            Ff = F.reshape(n, -1)
            mm = lambda X, Y: X @ Y.T                                  # noqa: E731
            H = mm(Fw * (Vc - Vho).ravel(), Ff)
            for i, (nz, nr, L, s2) in enumerate(st):
                H[i, i] += B.hwz * (nz + 0.5) + B.hwp * (2 * nr + L + 1)
            # spin-orbit
            Lam = np.array([s[2] for s in st])
            S2 = np.array([s[3] for s in st])
            up, dn = np.where(S2 == 1)[0], np.where(S2 == -1)[0]
            # diagonal: -2Σ Λ ∫ F_a (W_ρ/ρ) F_b
            Wr_over = (Wr / RHO).ravel()
            for grp in (up, dn):
                if len(grp):
                    M = mm(Fw[grp] * Wr_over, Ff[grp])
                    H[np.ix_(grp, grp)] += -S2[grp][:, None] * Lam[grp][None, :] * M   # -2Σ Λ <W_ρ/ρ>
            # off-diagonal: b has Σ=-1/2 (Λb), a has Σ=+1/2 (Λa = Λb - 1)
            if len(up) and len(dn):
                Lb = Lam[dn]
                M1 = mm(Fw[up], (-Wr * dFz[dn] + Wz * dFr[dn]).reshape(len(dn), -1))
                M2 = mm(Fw[up] * (Wz / RHO).ravel(), Ff[dn])
                Mud = M1 + M2 * Lb[None, :]
                H[np.ix_(up, dn)] += Mud
                H[np.ix_(dn, up)] += Mud.T
            H = 0.5 * (H + H.T)
            e, v = np.linalg.eigh(H)
            for k in np.where(e < emax)[0]:
                c2 = v[:, k] ** 2
                # asymptotic label: sum weights over (N, nz, Λ)
                agg = {}
                for (nz, nr, L, s2), c in zip(st, c2):
                    key = (nz + 2 * nr + L, nz, L)
                    agg[key] = agg.get(key, 0.0) + c
                (Nq, nzq, Lq), wq = max(agg.items(), key=lambda t: t[1])
                lab = f"{Fraction(two_omega, 2)}{'+' if par > 0 else '-'}[{Nq}{nzq}{Lq}]"
                levels.append(Level(float(e[k]), two_omega, par, lab, Lq, float(wq), int(k)))
    levels.sort(key=lambda l: l.e)
    return levels


def scaled(params, so=1.0):
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in params.items()}
    for iso in ("n", "p"):
        q[iso]["lam"] *= so
    return q


def fermi_level(levels, npart, delta):
    """BCS Fermi level λ for npart particles (2-fold degenerate levels, constant gap)."""
    e = np.array([l.e for l in levels])

    def count(lmb):
        Ek = np.sqrt((e - lmb) ** 2 + delta ** 2)
        return np.sum(1 - (e - lmb) / Ek) - npart

    lo, hi = e.min() - 20, e.max() + 5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if count(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def quasiparticles(levels, npart_odd, delta):
    """1-qp states of an odd system with npart_odd particles: list of (E_qp - E_min, level), sorted."""
    lmb = fermi_level(levels, npart_odd - 1, delta) * 0.5 + fermi_level(levels, npart_odd + 1, delta) * 0.5
    E = [(math.sqrt((l.e - lmb) ** 2 + delta ** 2), l) for l in levels]
    E.sort(key=lambda t: t[0])
    e0 = E[0][0]
    return [(x - e0, l) for x, l in E], lmb


def gm_coupling(lp: Level, ln: Level):
    """Gallagher-Moszkowski favoured K and parity for a proton ⊗ neutron pair."""
    sp = lp.two_omega - 2 * lp.lam            # 2Σ = 2Ω - 2Λ = ±1
    sn = ln.two_omega - 2 * ln.lam
    if sp == sn:
        K2 = lp.two_omega + ln.two_omega
    else:
        K2 = abs(lp.two_omega - ln.two_omega)
    return K2 // 2, lp.parity * ln.parity


def jpi_str(two_j, par):
    j = Fraction(two_j, 2)
    return f"{j}{'+' if par > 0 else '-'}"


# ----------------------------------------------------------------------------- deformations and data
DATA = ROOT / "data"


def _rows(path, ncol_min):
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            t = line.replace("+", " ").split() if "bskg03" in str(path) else line.split()
            if len(t) >= ncol_min and t[0].lstrip("-").isdigit() and t[1].lstrip("-").isdigit():
                yield t


@lru_cache
def deformations():
    """{source: {(Z, A): Shape}} for WS4, FRDM2012, HFB-31 and BSkG3 (axial equivalent of the BSkG3 shape)."""
    out = {}
    d = {}
    for t in _rows(DATA / "mass_models" / "ws4" / "WS4.txt", 11):
        try:
            d[(int(t[1]), int(t[0]))] = Shape(float(t[2]), float(t[3]), float(t[4]))
        except ValueError:
            pass
    out["WS4"] = d
    from .nuclear_data import load_frdm2012
    fr = load_frdm2012()
    out["FRDM2012"] = {k: Shape(r.beta2, r.beta4, r.beta6 if np.isfinite(r.beta6) else 0.0)
                       for k, r in fr.iterrows() if np.isfinite(r.beta2)}
    d = {}
    for t in _rows(DATA / "mass_models" / "bruslib" / "hfb31-dat", 15):
        try:
            d[(int(t[0]), int(t[1]))] = Shape(float(t[2]), float(t[3]), 0.0)
        except ValueError:
            pass
    out["HFB-31"] = d
    d = {}
    for t in _rows(DATA / "mass_models" / "bruslib" / "bskg03-dat", 16):
        try:
            b, b4, gam = float(t[2]), float(t[3]), float(t[5])
        except ValueError:
            continue
        d[(int(t[0]), int(t[1]))] = Shape(b if gam < 30 else -b, b4, 0.0)
    out["BSkG3"] = d
    return out


@lru_cache
def model_spins():
    """Ground-state J^π printed in the HFB-31 and BSkG3 tables: {source: {(Z, A): 'J±'}}."""
    out = {}
    for name, f, cj, cp in (("HFB-31 table", "hfb31-dat", 12, 14), ("BSkG3 table", "bskg03-dat", 12, 14)):
        d = {}
        for t in _rows(DATA / "mass_models" / "bruslib" / f, 15):
            try:
                J, P = float(t[cj]), int(float(t[cp]))
            except ValueError:
                continue
            if J < 90 and P in (1, -1):
                d[(int(t[0]), int(t[1]))] = jpi_str(int(round(2 * J)), P)
        out[name] = d
    return out


def parse_jpi(s):
    """NUBASE J^π field -> (set of 'J±' options, tentative flag); None if absent or from systematics."""
    s = s.strip().split()[0] if s.strip() else ""
    if not s or "#" in s or "high" in s or "low" in s:
        return None
    tent = "(" in s
    s = s.replace("(", "").replace(")", "").replace("*", "")
    opts = set()
    for o in s.split(","):
        o = o.strip()
        if not o or o[-1] not in "+-":
            continue
        try:
            j = Fraction(o[:-1])
        except ValueError:
            continue
        opts.add(f"{j}{o[-1]}")
    return (opts, tent) if opts else None


@lru_cache
def nubase_jpi():
    out = {}
    with open(DATA / "ame2020" / "nubase_4.mas20.txt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 100 or line[7] != "0":
                continue
            r = parse_jpi(line[88:102])
            if r:
                out[(int(line[4:7]), int(line[0:3]))] = r
    return out


# ----------------------------------------------------------------------------- predictions
_SPEC = {}


def levels_for(Z, N, shape, iso, params, nmax):
    key = (Z, N, shape, iso, id(params), nmax)
    if key not in _SPEC:
        _SPEC[key] = spectrum(Z, N, shape, iso, params=params, nmax=nmax)
    return _SPEC[key]


def predict(Z, A, shape, params=UNIVERSAL, nmax=14, ewin=0.3):
    """Predicted ground-state J^π, configuration and the low-lying alternatives (within ewin MeV)."""
    N = A - Z
    delta = 12.0 / math.sqrt(A)
    res = dict(Z=Z, A=A, b2=shape.b2, b4=shape.b4, b6=shape.b6)
    qp = {}
    for iso, npart in (("p", Z), ("n", N)):
        if npart % 2:
            q, lmb = quasiparticles(levels_for(Z, N, shape, iso, params, nmax), npart, delta)
            qp[iso] = q
            res[f"lambda_{iso}"] = lmb
    if len(qp) == 1:
        iso = next(iter(qp))
        q = qp[iso]
        l0 = q[0][1]
        res["gs_levels"] = {iso: l0}
        res.update(jpi=jpi_str(l0.two_omega, l0.parity), config=f"{iso}:{l0.label}",
                   alts=";".join(f"{jpi_str(l.two_omega, l.parity)}[{l.label}]@{e:.2f}" for e, l in q[1:6]
                                 if e <= ewin),
                   gap1=q[1][0], states=[(e, jpi_str(l.two_omega, l.parity), l.label) for e, l in q[:30]])
    elif len(qp) == 2:
        pairs = []
        for ep, lp in qp["p"][:8]:
            for en, ln in qp["n"][:8]:
                K, par = gm_coupling(lp, ln)
                pairs.append((ep + en, K, par, lp, ln))
        pairs.sort(key=lambda t: t[0])
        e0, K, par, lp, ln = pairs[0]
        res["gs_levels"] = {"p": lp, "n": ln}
        res.update(jpi=(f"{K}{'+' if par > 0 else '-'}" if K > 0 else f"0/1{'+' if par > 0 else '-'}"),
                   config=f"p:{lp.label} n:{ln.label}",
                   alts=";".join(f"{k}{'+' if pa > 0 else '-'}[p{a.label} n{b.label}]@{e - e0:.2f}"
                                 for e, k, pa, a, b in pairs[1:8] if e - e0 <= ewin),
                   gap1=pairs[1][0] - e0,
                   states=[(e - e0, f"{k}{'+' if pa > 0 else '-'}", f"p{a.label} n{b.label}")
                           for e, k, pa, a, b in pairs])
    else:
        res.update(jpi="0+", config="even-even", alts="", gap1=np.nan, states=[])
    return res


LETTER = "spdfghijklmno"


@lru_cache
def spherical_levels(Z, N, iso, so=1.0, emax=0.0, rmax=24.0, npts=1200):
    """Bound spherical levels [(e, n, l, 2j)] of the same potential from a radial finite-difference solver."""
    from scipy.linalg import eigh_tridiagonal
    A = Z + N
    I = (N - Z) / A
    p = UNIVERSAL[iso]
    sgn = 1.0 if iso == "p" else -1.0
    V0 = UNIVERSAL["V0"] * (1 + sgn * UNIVERSAL["kappa"] * I)
    R0, R0so = p["r0"] * A ** (1 / 3), p["r0so"] * A ** (1 / 3)
    mu = M_N * (A - 1) / A
    lam_c2 = p["lam"] * so * (HBARC / (2 * mu)) ** 2
    h = rmax / npts
    r = h * np.arange(1, npts + 1)
    Vc = -V0 / (1 + np.exp((r - R0) / p["a"]))
    if iso == "p":
        Rc = R0
        Vc = Vc + np.where(r < Rc, (Z - 1) * E2 / (2 * Rc) * (3 - (r / Rc) ** 2), (Z - 1) * E2 / r)
    x = (r - R0so) / p["aso"]
    dW = lam_c2 * V0 * np.exp(x) / (1 + np.exp(x)) ** 2 / p["aso"]          # dW/dr > 0
    out = []
    for l_ in range(0, 12):
        for tj in ((2 * l_ + 1, 2 * l_ - 1) if l_ > 0 else (1,)):
            ls = l_ if tj == 2 * l_ + 1 else -(l_ + 1)                     # <L·σ>/ħ
            V = Vc - dW / r * ls + HB2M * l_ * (l_ + 1) / r ** 2
            d = 2 * HB2M / h ** 2 + V
            e = eigh_tridiagonal(d, -HB2M / h ** 2 * np.ones(npts - 1), eigvals_only=True,
                                 select="v", select_range=(-200.0, emax))
            for n_, ee in enumerate(np.sort(e)):
                out.append((float(ee), n_ + 1, l_, tj))
    return sorted(out)


@lru_cache
def spherical_table(Z, N, iso, so=1.0):
    """{(2Ω, π, k): ('n l_j', 2j, l)}: the spherical orbital to which the k-th level of the (Ω, π) block connects at
    β → 0 (no crossings within a block: its k-th level is the k-th spherical level with j ≥ Ω and that parity)."""
    sph = spherical_levels(Z, N, iso, so)
    out = {}
    for two_omega in range(1, 2 * 12 + 2, 2):
        for pi in (1, -1):
            cand = [s for s in sph if s[3] >= two_omega and (-1) ** s[2] == pi]
            for k, (e, n_, l_, tj) in enumerate(cand):
                out[(two_omega, pi, k)] = (f"{n_}{LETTER[l_]}{tj}/2", tj, l_)
    return out


def spherical_gs(Z, A, so=1.0):
    """Ground state at β = 0: the partly filled spherical orbital(s) by sequential filling; J^π and labels."""
    sph = {}
    for iso, npart in (("p", Z), ("n", A - Z)):
        if npart % 2 == 0:
            continue
        filled = 0
        for e, n_, l_, tj in spherical_levels(Z, A - Z, iso, so):
            filled += tj + 1
            if filled >= npart:
                sph[iso] = (f"{n_}{LETTER[l_]}{tj}/2", tj, l_)
                break
    return sph


def spherical_jpi(sph):
    """J^π in the spherical limit: j of the odd orbital, or the Nordheim rule for an odd proton and neutron."""
    if any(v is None for v in sph.values()):
        return ""
    if len(sph) == 1:
        lab, tj, l_ = next(iter(sph.values()))
        return jpi_str(tj, (-1) ** l_)
    (_, tjp, lp), (_, tjn, ln) = sph["p"], sph["n"]
    par = "+" if (-1) ** (lp + ln) > 0 else "-"
    nord = (tjp - 2 * lp) + (tjn - 2 * ln)            # 2(j_p - l_p) + 2(j_n - l_n) ∈ {-2, 0, 2}
    lo, hi = abs(tjp - tjn) // 2, (tjp + tjn) // 2
    return f"{lo}{par}" if nord == 0 else f"{lo}{par}/{hi}{par}"


def matches(pred_jpi, exp):
    if pred_jpi.startswith("0/1"):
        return bool({"0" + pred_jpi[-1], "1" + pred_jpi[-1]} & exp)
    return pred_jpi in exp


CHAINS = {"3n": [(119, 296), (117, 292), (115, 288), (113, 284), (111, 280), (109, 276), (107, 272), (105, 268)],
          "4n": [(119, 295), (117, 291), (115, 287), (113, 283), (111, 279), (109, 275), (107, 271), (105, 267)]}


def favoured_ex(parent, daughter):
    """Excitation energy in the daughter of the parent's ground-state configuration (favoured alpha decay)."""
    for e, j, lab in daughter["states"]:
        if lab.replace("p:", "p").replace("n:", "n") == parent["config"].replace("p:", "p").replace("n:", "n") \
                or (":" in parent["config"] and lab == parent["config"].split(":", 1)[1]):
            return e, j
    return np.nan, ""


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmax", type=int, default=16)
    ap.add_argument("--nmax-val", type=int, default=14)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    D = deformations()
    exp = nubase_jpi()
    tabs = model_spins()
    # ---------------------------------------------------------------- validation on measured J^π
    val = []
    keys = sorted(k for k in exp if 92 <= k[0] <= 110 and k[1] - k[0] >= 142 and (k[0] % 2 or (k[1] - k[0]) % 2))
    for Z, A in keys:
        opts, tent = exp[(Z, A)]
        cls = "odd-odd" if Z % 2 and (A - Z) % 2 else "odd-A"
        for src, d in D.items():
            if (Z, A) not in d:
                continue
            r = predict(Z, A, d[(Z, A)], nmax=args.nmax_val)
            alt = {a.split("[")[0] for a in r["alts"].split(";") if a}
            val.append(dict(Z=Z, A=A, cls=cls, source=f"WS+{src}", exp="/".join(sorted(opts)), tentative=tent,
                            pred=r["jpi"], config=r["config"], b2=r["b2"], gap1=r["gap1"],
                            match=matches(r["jpi"], opts),
                            match_win=matches(r["jpi"], opts) or any(matches(a, opts) for a in alt)))
        for src, d in tabs.items():
            if (Z, A) in d:
                val.append(dict(Z=Z, A=A, cls=cls, source=src, exp="/".join(sorted(opts)), tentative=tent,
                                pred=d[(Z, A)], config="", b2=np.nan, gap1=np.nan,
                                match=d[(Z, A)] in opts, match_win=np.nan))
    V = pd.DataFrame(val)
    V.to_csv(OUT / "validation.csv", index=False)
    summ = (V.groupby(["cls", "source"])
              .agg(n=("match", "size"), frac_match=("match", "mean"), frac_within_0p3MeV=("match_win", "mean"))
              .reset_index())
    firm = V[~V.tentative].groupby(["cls", "source"]).agg(n_firm=("match", "size"), frac_match_firm=("match", "mean"))
    summ = summ.merge(firm.reset_index(), on=["cls", "source"], how="left")
    summ.to_csv(OUT / "validation_summary.csv", index=False)
    print(summ.round(2).to_string(index=False))
    # ---------------------------------------------------------------- decay chains of 296,295 119
    # HFB-31 / BSkG3 deformations are moment-derived β (≈25 % larger than shape parameters) and fail the validation
    # when used as Woods-Saxon shapes; the chains use the WS4 and FRDM2012 shapes only.
    variants = {"universal": 1.0, "so-10%": 0.9, "so+10%": 1.1}
    rows, lev = [], []
    for ch, nuc in CHAINS.items():
        for src in ("WS4", "FRDM2012"):
            d = D[src]
            for vn, so in variants.items():
                par = scaled(UNIVERSAL, so)
                prev = None
                for Z, A in nuc:
                    if (Z, A) not in d:
                        prev = None
                        continue
                    r = predict(Z, A, d[(Z, A)], params=par, nmax=args.nmax)
                    sph = {iso: spherical_table(Z, A - Z, iso, so).get((l.two_omega, l.parity, l.k))
                           for iso, l in r["gs_levels"].items()}
                    row = dict(chain=ch, Z=Z, A=A, source=src, params=vn, b2=r["b2"], b4=r["b4"], b6=r["b6"],
                               jpi=r["jpi"], config=r["config"], gap1=r["gap1"], alts=r["alts"],
                               sph=" ".join(f"{i}:{v[0]}" for i, v in sph.items() if v),
                               jpi_sph=spherical_jpi(sph))
                    s0 = spherical_gs(Z, A, so)
                    row.update(sph_beta0=" ".join(f"{i}:{v[0]}" for i, v in s0.items()), jpi_beta0=spherical_jpi(s0))
                    if prev is not None:      # the previous nucleus is the alpha parent of this one
                        ex, j = favoured_ex(prev, r)
                        rows[-1].update(favoured_daughter_Ex=ex, favoured_daughter_J=j)
                    rows.append(row)
                    for e, j, lab in r["states"][:12]:
                        lev.append(dict(chain=ch, Z=Z, A=A, source=src, params=vn, E=e, jpi=j, config=lab))
                    prev = r
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "chain_spins.csv", index=False)
    pd.DataFrame(lev).to_csv(OUT / "chain_levels.csv", index=False)
    u = C[C.params == "universal"]
    print(u.pivot_table(index=["chain", "Z", "A"], columns="source", values="jpi", aggfunc="first").to_string())
    for (ch, Z, A), g in C.groupby(["chain", "Z", "A"]):
        print(ch, Z, A, dict(g.jpi.value_counts()))


if __name__ == "__main__":
    main()
