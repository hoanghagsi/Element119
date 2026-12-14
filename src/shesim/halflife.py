"""Half-lives of superheavy nuclei around the island of stability (Z = 100–126, N = 144–200).

Decay modes: α, spontaneous fission (SF), β−, β+/EC. Q values and fission barriers come from several models
(nuclear_data.mass_tables / barrier_tables); the half-life formulas are calibrated on
NUBASE2020 + AME2020 and tested in EXTRAPOLATION (calibration on Z ≤ 103 -> prediction of the measured Z ≥ 104).

Each "model chain" = one mass table (for Q_α, Q_EC, Q_β−) + the matching fission-barrier sources:
  α-UDL : Universal Decay Law (Qi et al. PRL 103 072501, 2009), original coefficients + fitted offsets for the
          even-even / odd-A / odd-odd classes.
  α-GLM : WKB tunnelling through the Coulomb barrier outside R = r0 (A_d^1/3 + 4^1/3) (Gamow-like,
          Zdeb, Warda, Pomorski PRC 87 024308, 2013); fit of r0, log10 ν and the odd hindrance.
  SF    : log10 T_sf = c0 + c1·B_f + c2·(Z²/A − 40) + h_odd, fitted separately for each B_f source:
          "TF-*": B_f = B_TF(Myers–Świątecki PRC 60 014606, 1999; as in KEWPIE2) − E_sh(ground state)
          "T-*" : the barrier table of the model (BFWS4, Möller, Koura, BSkG3).
  β     : T = 10^(log ft) / f; f computed numerically (relativistic Fermi function; K + L1 electron capture as defined by
          Bambynek et al. RMP 49 77, 1977); log ft distribution calibrated on Z ≥ 93.
Uncertainty (Monte Carlo): model chain × α/SF variant × Q noise (rms Q error of each mass table
against AME2020 in the heavy region) × residual scatter of each formula.

Run:  python -m shesim.halflife [--K 300] [--nchain 3000]
Ra:    results/halflife/*.csv
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import loggamma

from . import nuclear_data as nd

OUT = nd.ROOT / "results" / "halflife"
ALPHA = 1 / 137.035999084
ME = 0.51099895                      # m_e c² (MeV)
LN2 = np.log(2.0)
HBARC = 197.3269804                  # MeV fm
E2C = 1.439964                       # e² (MeV fm)
LAMBDA_C = 386.15926796              # ħ/(m_e c) (fm)
MODES = ("A", "SF", "EC", "Bm")      # α, spontaneous fission, β+/EC, β−
MODE_LABEL = {"A": "α", "SF": "SF", "EC": "β+/EC", "Bm": "β−"}
CLS = ("ee", "oA", "oo")
QA_EST_MAX = 0.15                    # MeV: accept AME '#' Q_α values with an uncertainty up to this

# model chains: mass table + the B_f sources used for SF
CHAINS = {
    "WS4": dict(mass="WS4", sf=("TF-WS4", "T-BFWS4"), family="macroscopic-microscopic"),
    "WS4+RBF": dict(mass="WS4+RBF", sf=("TF-WS4", "T-BFWS4"), family="macroscopic-microscopic"),
    "FRDM2012": dict(mass="FRDM2012", sf=("TF-FRDM2012", "T-FRDM"), family="macroscopic-microscopic"),
    "FRDM1995": dict(mass="FRDM1995", sf=("TF-FRDM1995", "T-FRDM"), family="macroscopic-microscopic"),
    "KTUY05": dict(mass="KTUY05", sf=("TF-KTUY05", "T-KTUY"), family="macroscopic-microscopic"),
    "HFB-31": dict(mass="HFB-31", sf=("T-BSkG3",), family="self-consistent (Skyrme-HFB)"),
    "BSkG3": dict(mass="BSkG3", sf=("T-BSkG3",), family="self-consistent (Skyrme-HFB)"),
}
ALPHA_VARIANTS = ("UDL", "GLM")


# ============================================================================ experimental data
@lru_cache
def load_qalpha_ame() -> pd.DataFrame:
    """Q_α (MeV) from AME2020 rct1.mas20 (third column: Q(a)); flag est = '#' value.
    Note: AME flags with '#' the Q_α of many odd nuclei of the ⁴⁸Ca chains (ground-to-ground transition not certain)
    although the uncertainty is only ~0.1 MeV; exp_table() accepts '#' values with an uncertainty ≤ QA_EST_MAX."""
    rows = []
    with open(nd.DATA / "ame2020" / "rct1.mas20.txt", encoding="latin-1") as fh:
        for line in fh:
            a, z = line[1:4].strip(), line[8:11].strip()
            if len(line) < 40 or not (a.isdigit() and z.isdigit()):
                continue
            toks = line[12:].split()
            vals, k = [], 0
            try:
                while k < len(toks) and len(vals) < 3:
                    if toks[k] == "*":
                        vals.append((np.nan, np.nan, True))
                        k += 1
                    else:
                        vals.append((float(toks[k].replace("#", ".")) / 1e3,
                                     float(toks[k + 1].replace("#", ".")) / 1e3, "#" in toks[k]))
                        k += 2
            except (ValueError, IndexError):
                continue
            if len(vals) == 3:
                rows.append(dict(Z=int(z), A=int(a), Qa=vals[2][0], dQa=vals[2][1], Qa_est=vals[2][2]))
    return nd._finish(pd.DataFrame(rows))


_BR = re.compile(r"^(B\+SF|ECSF|B-SF|B\+p|B-n|2B-|B\+|B-|EC|e\+|SF|IT|A)\s*(=|~|<|>|\?)?\s*"
                 r"([0-9.]+(?:[eE][-+]?[0-9]+)?)?")
_BR_KEY = {"B+": "EC", "EC": "EC", "e+": "EC", "B-": "Bm", "A": "A", "SF": "SF"}


def parse_branches(s) -> dict:
    """NUBASE decay string ('A=59 11;SF=41 11', 'SF~100;A ?', ...) -> {mode: branching (0–1) or NaN}."""
    out = {}
    for part in str(s).split(";"):
        m = _BR.match(part.strip())
        if not m:
            continue
        mode, op, val = m.groups()
        key = _BR_KEY.get(mode)
        if key is None:
            continue
        frac = float(val) / 100 if (val and op in ("=", "~", ">", None)) else np.nan
        if np.isfinite(frac):
            out[key] = out.get(key, 0.0) + frac if np.isfinite(out.get(key, np.nan)) else frac
        else:
            out.setdefault(key, np.nan)
    return out


def nuc_class(Z, A):
    Z = np.asarray(Z)
    N = np.asarray(A) - Z
    return np.where((Z % 2 == 0) & (N % 2 == 0), "ee", np.where((Z % 2 == 1) & (N % 2 == 1), "oo", "oA"))


@lru_cache
def exp_table(Zmin: int = 90) -> pd.DataFrame:
    """Ground states with Z ≥ Zmin and a measured T½: branchings and EXPERIMENTAL Q_α/Q_EC/Q_β− (no '#')."""
    nb = nd.load_nubase()
    qa = load_qalpha_ame()
    ame = nd.load_ame()
    mexp = ame[~ame.est]["dM"]
    rows = []
    for (Z, A), r in nb.iterrows():
        if Z < Zmin or not np.isfinite(r.T12_s) or r.T12_est:
            continue
        br = parse_branches(r.decay)
        q = qa.loc[(Z, A)] if (Z, A) in qa.index else None
        m0, mEC, mBm = (mexp.get(k, np.nan) for k in ((Z, A), (Z - 1, A), (Z + 1, A)))
        rows.append(dict(Z=Z, A=A, N=A - Z, T12=r.T12_s, decay=r.decay,
                         bA=br.get("A", np.nan), bSF=br.get("SF", np.nan),
                         bEC=br.get("EC", np.nan), bBm=br.get("Bm", np.nan),
                         Qa=(q.Qa if q is not None and (not q.Qa_est or q.dQa <= QA_EST_MAX) else np.nan),
                         Qa_est=bool(q is not None and q.Qa_est),
                         Qec=m0 - mEC, Qbm=m0 - mBm))
    df = pd.DataFrame(rows)
    df["cls"] = nuc_class(df.Z, df.A)
    return df


# ============================================================================ model tables
@lru_cache
def esh_tables() -> dict:
    return {"WS4": nd.load_ws4()["Esh"], "FRDM2012": nd.load_frdm2012()["Esp"],
            "FRDM1995": nd.load_kewpie_table("MollerNix")["Esh"], "KTUY05": nd.load_kewpie_table("Koura")["Esh"]}


def b_tf(Z, A):
    """Macroscopic Thomas-Fermi barrier (Myers & Świątecki PRC 60 014606, 1999), as FisBar1 of KEWPIE2."""
    Z = np.asarray(Z, float)
    A = np.asarray(A, float)
    I = (A - 2 * Z) / A
    k = 1.9 + (Z - 80) / 75
    S = A ** (2 / 3) * (1 - k * I ** 2)
    X = Z ** 2 / (A * (1 - k * I ** 2))
    X0, X1 = 48.5428, 34.15
    F = np.where((X >= 30) & (X <= X1), 0.595553 - 0.124136 * (X - X1),
                 np.where((X > X1) & (X <= X0), 0.000199749 * (X0 - X) ** 3, 0.0))
    return np.maximum(F * S, 0.0)


def _look(series: pd.Series, Z, A) -> np.ndarray:
    idx = pd.MultiIndex.from_arrays([np.asarray(Z, int), np.asarray(A, int)])
    return series.reindex(idx).to_numpy(dtype=float)


def bf_lookup(src: str, Z, A) -> np.ndarray:
    if src.startswith("TF-"):
        return b_tf(Z, A) - _look(esh_tables()[src[3:]], Z, A)
    tab = {"T-BFWS4": "WS4", "T-FRDM": "FRDM(KEWPIE2)", "T-KTUY": "KTUY(KEWPIE2)", "T-BSkG3": "BSkG3"}[src]
    return _look(nd.barrier_tables()[tab], Z, A)


def model_q(mass: str, Z, A) -> dict:
    """Q_α, Q_EC, Q_β− (MeV) from the model ONLY (parent and daughter from the same table)."""
    M = nd.mass_tables()[mass]
    Z = np.asarray(Z)
    A = np.asarray(A)
    m0 = _look(M, Z, A)
    return dict(Qa=m0 - _look(M, Z - 2, A - 4) - nd.ME_ALPHA,
                Qec=m0 - _look(M, Z - 1, A), Qbm=m0 - _look(M, Z + 1, A))


# ============================================================================ α formulas
def udl(Z, A, Q):
    Z = np.asarray(Z, float)
    A = np.asarray(A, float)
    Q = np.asarray(Q, float)
    Zd, Ad = Z - 2, A - 4
    Ared = 4 * Ad / A
    with np.errstate(invalid="ignore", divide="ignore"):
        v = 0.4314 * 2 * Zd * np.sqrt(Ared / Q) - 0.4087 * np.sqrt(Ared * 2 * Zd * (Ad ** (1 / 3) + 4 ** (1 / 3))) \
            - 25.7725
    return np.where(Q > 0, v, np.inf)


def glm(Z, A, Q, r0, lognu):
    Z = np.asarray(Z, float)
    A = np.asarray(A, float)
    Q = np.asarray(Q, float)
    Zd, Ad = Z - 2, A - 4
    mu = 4 * Ad / (Ad + 4) * nd.AMU_MEV
    with np.errstate(invalid="ignore", divide="ignore"):
        R = r0 * (Ad ** (1 / 3) + 4 ** (1 / 3))
        b = 2 * Zd * E2C / Q
        x = np.clip(R / b, 0, 1)
        G = np.sqrt(2 * mu * np.abs(Q)) / HBARC * b * (np.arccos(np.sqrt(x)) - np.sqrt(x * (1 - x)))
        v = np.log10(LN2) - lognu + 2 * G / np.log(10)
    return np.where(Q > 0, v, np.inf)


def alpha_log10T(var, fit, Z, A, Q, cls):
    h = np.select([cls == "ee", cls == "oA", cls == "oo"], [fit["h"]["ee"], fit["h"]["oA"], fit["h"]["oo"]])
    if Q.ndim == 2:
        h = h[:, None]
    if var == "UDL":
        return udl(Z if Q.ndim == 1 else np.asarray(Z)[:, None], A if Q.ndim == 1 else np.asarray(A)[:, None], Q) + h
    Zc = Z if Q.ndim == 1 else np.asarray(Z)[:, None]
    Ac = A if Q.ndim == 1 else np.asarray(A)[:, None]
    return glm(Zc, Ac, Q, fit["r0"], fit["lognu"]) + h


def fit_alpha(d: pd.DataFrame) -> dict:
    d = d[np.isfinite(d.Qa) & np.isfinite(d.bA) & (d.bA > 0)]
    y = np.log10(d.T12 / d.bA).to_numpy()
    Z, A, Q, c = d.Z.to_numpy(), d.A.to_numpy(), d.Qa.to_numpy(), d.cls.to_numpy()
    out = {}
    r = y - udl(Z, A, Q)
    hU = {k: float(np.mean(r[c == k])) if np.any(c == k) else 0.0 for k in CLS}
    fu = dict(h=hU)
    out["UDL"] = fu

    def res(p):
        return glm(Z, A, Q, p[0], p[1]) + p[2] * (c == "oA") + p[3] * (c == "oo") - y

    sol = least_squares(res, [1.2, 20.5, 0.5, 1.0])
    out["GLM"] = dict(r0=float(sol.x[0]), lognu=float(sol.x[1]), h=dict(ee=0.0, oA=float(sol.x[2]), oo=float(sol.x[3])))
    for k in ALPHA_VARIANTS:
        pred = alpha_log10T(k, out[k], Z, A, Q, c)
        out[k]["rms"] = float(np.sqrt(np.mean((pred - y) ** 2)))
        out[k]["n"] = int(len(y))
    return out


# ============================================================================ SF formulas
SF_FORMS = {"lin": ("c0", "Bf", "x"), "quad": ("c0", "Bf", "x", "x2")}
SF_SOURCES = sorted({s for c in CHAINS.values() for s in c["sf"]})


def sf_design(Z, A, Bf, cls, cols):
    Z = np.asarray(Z, float)
    A = np.asarray(A, float)
    full = dict(c0=np.ones_like(Bf, dtype=float), Bf=Bf, x=Z ** 2 / A - 40, x2=(Z ** 2 / A - 40) ** 2,
                oA=(cls == "oA").astype(float), oo=(cls == "oo").astype(float))
    return np.column_stack([full[k] for k in cols])


def sf_log10T(fit, Z, A, Bf, cls):
    X = sf_design(Z, A, Bf, cls, fit["cols"])
    return X @ np.asarray(fit["coef"])


def fit_sf(d: pd.DataFrame, key: str) -> dict:
    """key = 'source|form', form ∈ SF_FORMS: lin = c0 + c1 B_f + c2 x; quad adds c3 x² (x = Z²/A − 40)."""
    src, form = key.split("|")
    d = d[np.isfinite(d.bSF) & (d.bSF > 0)].copy()
    d["Bf"] = bf_lookup(src, d.Z, d.A)
    d = d[np.isfinite(d.Bf)]
    y = np.log10(d.T12 / d.bSF).to_numpy()
    cls = d.cls.to_numpy()
    cols = list(SF_FORMS[form]) + [k for k in ("oA", "oo") if (cls == k).sum() >= 3]
    X = sf_design(d.Z, d.A, d.Bf.to_numpy(), cls, cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rms = float(np.sqrt(np.mean((X @ coef - y) ** 2)))
    return dict(cols=cols, coef=[float(v) for v in coef], rms=rms, n=int(len(y)))


# ============================================================================ β: Fermi function, f
_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


def _f_beta(Zd: float, A: float, Q: float) -> float:
    """f0 = ∫_1^W0 F0(Zd,W) p W (W0−W)² dW; Zd>0 for β− (daughter charge), Zd<0 for β+."""
    if not Q > 0:
        return 0.0
    W0 = 1 + Q / ME
    W = 1 + (W0 - 1) * (_GL_X + 1) / 2
    w = _GL_W * (W0 - 1) / 2
    p = np.sqrt(W ** 2 - 1)
    g = np.sqrt(1 - (ALPHA * Zd) ** 2)
    eta = ALPHA * Zd * W / p
    R = 1.2 * A ** (1 / 3) / LAMBDA_C
    lnF = (np.log(2 * (1 + g)) + 2 * (g - 1) * np.log(2 * p * R) + np.pi * eta
           + 2 * np.real(loggamma(g + 1j * eta)) - 2 * np.real(loggamma(2 * g + 1)))
    return float(np.sum(w * np.exp(lnF) * p * W * (W0 - W) ** 2))


def _f_ec(Zp: float, A: float, Q: float) -> float:
    """f_EC = (π/2) Σ q_x² g_x(R)² (Bambynek 1977), g_K from the point-charge Dirac 1s solution; L1 = K/8."""
    lam = ALPHA * Zp
    g = np.sqrt(1 - lam ** 2)
    R = 1.2 * A ** (1 / 3) / LAMBDA_C
    N2 = (1 + g) * (2 * lam) ** 3 / (2 * np.exp(loggamma(2 * g + 1).real))
    gK2 = N2 * (2 * lam * R) ** (2 * g - 2)
    BK = ME * (1 - g)
    BL = ME - ME / np.sqrt(1 + (lam / (1 + g)) ** 2)
    qK = max(Q - BK, 0.0) / ME
    qL = max(Q - BL, 0.0) / ME
    return float(np.pi / 2 * gK2 * (qK ** 2 + qL ** 2 / 8))


QGRID = np.geomspace(1e-3, 15.0, 260)
ZGRID = np.arange(80, 131)


@lru_cache
def logf_tables():
    """log10 f on a (parent Z, Q) grid: 'Bm' (β−) and 'EC' (EC + β+)."""
    tb = np.full((len(ZGRID), len(QGRID)), -60.0)
    te = np.full_like(tb, -60.0)
    for i, Z in enumerate(ZGRID):
        A = round(2.55 * Z)
        for j, Q in enumerate(QGRID):
            fb = _f_beta(Z + 1, A, Q)
            fe = _f_ec(Z, A, Q) + (_f_beta(-(Z - 1), A, Q - 2 * ME) if Q > 2 * ME else 0.0)
            tb[i, j] = np.log10(fb) if fb > 0 else -60.0
            te[i, j] = np.log10(fe) if fe > 0 else -60.0
    return tb, te


def log10_f(kind: str, Z, Q):
    """Interpolate log10 f in log Q; Q ≤ Q_min ⇒ −60 (closed channel)."""
    tb, te = logf_tables()
    t = tb if kind == "Bm" else te
    Z = np.asarray(Z)
    Q = np.asarray(Q, float)
    zi = np.clip(Z - ZGRID[0], 0, len(ZGRID) - 1).astype(int)
    if Q.ndim == 2:
        zi = np.broadcast_to(zi[:, None], Q.shape)
    lq = np.log(np.clip(Q, QGRID[0], QGRID[-1]))
    lg = np.log(QGRID)
    j = np.clip(np.searchsorted(lg, lq) - 1, 0, len(QGRID) - 2)
    u = (lq - lg[j]) / (lg[j + 1] - lg[j])
    v = t[zi, j] * (1 - u) + t[zi, j + 1] * u
    return np.where(Q > QGRID[0], v, -60.0)


def fit_logft(d: pd.DataFrame) -> dict:
    rows = []
    for _, r in d.iterrows():
        for kind, b, Q in (("EC", r.bEC, r.Qec), ("Bm", r.bBm, r.Qbm)):
            if np.isfinite(b) and b > 0 and np.isfinite(Q) and Q > 0:
                lf = float(log10_f(kind, np.array([r.Z]), np.array([Q]))[0])
                if lf > -50:
                    rows.append(dict(Z=r.Z, A=r.A, kind=kind, Q=Q, logft=lf + np.log10(r.T12 / b)))
    t = pd.DataFrame(rows, columns=["Z", "A", "kind", "Q", "logft"])
    if t.empty:
        return dict(mu=np.nan, sd=np.nan, mean=np.nan, std=np.nan, n=0, table=t)
    return dict(mu=float(t.logft.median()), sd=float(1.4826 * np.median(np.abs(t.logft - t.logft.median()))),
                mean=float(t.logft.mean()), std=float(t.logft.std()), n=int(len(t)), table=t)


# ============================================================================ calibration and Q noise
@lru_cache
def embedded(mass: str) -> frozenset:
    """(Z, A) for which the model table holds the AME2020 value (±5 keV, '#' included): hybrid tables
    (MollerNix.dat of KEWPIE2 contains measured masses for ~31 % of the known nuclei)."""
    M = nd.mass_tables()[mass]
    ame = nd.load_ame()["dM"]
    c = M.index.intersection(ame.index)
    e = (M.loc[c] - ame.loc[c]).abs() < 0.005
    return frozenset(e[e].index)


def is_embedded(mass, Z, A) -> np.ndarray:
    E = embedded(mass)
    return np.array([(int(z), int(a)) in E for z, a in zip(np.asarray(Z), np.asarray(A))], dtype=bool)


def q_sigma() -> dict:
    """rms(Q_model − Q_exp) for each table: Q_α (Z ≥ 100), Q_EC/Q_β− (Z ≥ 93).
    Pairs whose parent or daughter mass is an embedded measured value are dropped (see embedded())."""
    d = exp_table()
    out = {}
    Z, A = d.Z.to_numpy(), d.A.to_numpy()
    for ch in CHAINS.values():
        m = ch["mass"]
        q = model_q(m, Z, A)
        e0 = is_embedded(m, Z, A)
        ea = e0 | is_embedded(m, Z - 2, A - 4)
        ra = (q["Qa"] - d.Qa.to_numpy())[(Z >= 100) & ~ea]
        rb = np.concatenate([(q["Qec"] - d.Qec.to_numpy())[~(e0 | is_embedded(m, Z - 1, A))],
                             (q["Qbm"] - d.Qbm.to_numpy())[~(e0 | is_embedded(m, Z + 1, A))]])
        ra, rb = ra[np.isfinite(ra)], rb[np.isfinite(rb)]
        out[m] = dict(sQa=float(np.sqrt(np.mean(ra ** 2))), bQa=float(np.mean(ra)), nQa=int(len(ra)),
                      sQb=float(np.sqrt(np.mean(rb ** 2))), nQb=int(len(rb)),
                      frac_embedded_Z100=float(np.mean(e0[Z >= 100])))
    return out


def calibrate(sel=None, Zmin_a=98, Zmin_sf=94, Zmin_b=93) -> dict:
    """Calibrate all formulas on the subset sel(exp_table()) (default: all)."""
    d = exp_table()
    sel = sel or (lambda x: x)
    return dict(alpha=fit_alpha(sel(d[d.Z >= Zmin_a])),
                sf={f"{s}|{f}": fit_sf(sel(d[d.Z >= Zmin_sf]), f"{s}|{f}") for s in SF_SOURCES for f in SF_FORMS},
                logft=fit_logft(sel(d[d.Z >= Zmin_b])))


def formula_test(fits_lo: dict, d: pd.DataFrame) -> pd.DataFrame:
    """Formula-level test on the test set d (outside the calibration sample) with EXPERIMENTAL Q and branchings."""
    rows = []
    a = d[np.isfinite(d.Qa) & np.isfinite(d.bA) & (d.bA > 0)]
    y = np.log10(a.T12 / a.bA).to_numpy()
    for k in ALPHA_VARIANTS:
        p = alpha_log10T(k, fits_lo["alpha"][k], a.Z.to_numpy(), a.A.to_numpy(), a.Qa.to_numpy(), a.cls.to_numpy())
        r = p - y
        rows.append(dict(formula=f"α-{k}", n=len(r), bias=r.mean(), rms=np.sqrt(np.mean(r ** 2)),
                         rms_fit=fits_lo["alpha"][k]["rms"]))
    s = d[np.isfinite(d.bSF) & (d.bSF > 0)]
    for key, f in fits_lo["sf"].items():
        src = key.split("|")[0]
        Bf = bf_lookup(src, s.Z, s.A)
        ok = np.isfinite(Bf)
        if ok.sum() == 0:
            continue
        p = sf_log10T(f, s.Z.to_numpy()[ok], s.A.to_numpy()[ok], Bf[ok], s.cls.to_numpy()[ok])
        r = p - np.log10(s.T12 / s.bSF).to_numpy()[ok]
        rows.append(dict(formula=f"SF[{key}]", n=len(r), bias=r.mean(), rms=np.sqrt(np.mean(r ** 2)),
                         rms_fit=f["rms"]))
    t = fit_logft(d[d.Z >= 93])["table"] if len(d) else pd.DataFrame()
    if len(t):
        r = t.logft.to_numpy() - fits_lo["logft"]["mu"]
        rows.append(dict(formula="β log ft", n=len(r), bias=r.mean(), rms=np.sqrt(np.mean(r ** 2)),
                         rms_fit=fits_lo["logft"]["sd"]))
    return pd.DataFrame(rows)


SF_BIAS_MAX, SF_RMS_MAX = 3.0, 3.5
N_CUT = 170                          # boundary of the extrapolation test in N


def screen_sf(test: pd.DataFrame, nmin=3) -> list:
    """Keep the {B_f source × form} combinations with |bias| ≤ 3 and rms ≤ 3.5 orders in the N-extrapolation test."""
    t = test[test.formula.str.startswith("SF[")]
    ok = t[(t.n >= nmin) & (t.bias.abs() <= SF_BIAS_MAX) & (t.rms <= SF_RMS_MAX)]
    return [f[3:-1] for f in ok.formula]


def sf_variants(chain: str, fits: dict) -> list:
    acc = fits.get("accepted", list(fits["sf"]))
    return [k for k in fits["sf"] if k in acc and k.split("|")[0] in CHAINS[chain]["sf"]]


# ============================================================================ Monte Carlo ensemble
def variant_logT(chain: str, avar: str, svar: str, Z, A, fits, sig, qsig, K, rng, noise=True) -> dict:
    """Partial log10 T (n, K) for one chain + variant. inf = closed channel; NaN = not computable."""
    ch = CHAINS[chain]
    Z = np.asarray(Z)
    A = np.asarray(A)
    n = len(Z)
    q = model_q(ch["mass"], Z, A)
    cls = nuc_class(Z, A)
    qs = qsig[ch["mass"]]
    nz = (lambda s: rng.normal(0, s, (n, K))) if noise else (lambda s: np.zeros((n, K)))
    Qa = q["Qa"][:, None] + nz(qs["sQa"])
    la = alpha_log10T(avar, fits["alpha"][avar], Z, A, Qa, cls) + nz(sig["A"][avar])
    la = np.where(np.isfinite(q["Qa"])[:, None], la, np.nan)
    Bf = bf_lookup(svar.split("|")[0], Z, A)
    lsf = sf_log10T(fits["sf"][svar], Z, A, np.nan_to_num(Bf), cls)[:, None] + nz(sig["SF"][svar])
    lsf = np.where(np.isfinite(Bf)[:, None], lsf, np.nan)
    lft = fits["logft"]["mu"] + nz(fits["logft"]["sd"])
    out = dict(A=la, SF=lsf)
    for kind, key in (("EC", "Qec"), ("Bm", "Qbm")):
        Qb = q[key][:, None] + nz(qs["sQb"])
        lf = log10_f(kind, Z, Qb)
        lb = np.where(lf > -50, lft - lf, np.inf)
        out[kind] = np.where(np.isfinite(q[key])[:, None], lb, np.nan)
    return out


def combine(parts: dict):
    """Total log10 T and branchings from the partial log10 T."""
    L = np.stack([parts[m] for m in MODES])               # (4, n, K)
    bad = np.any(np.isnan(L), axis=0)
    lam = np.where(np.isfinite(L), 10.0 ** (-np.where(np.isfinite(L), L, 0)), 0.0)
    tot = lam.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = np.where(tot > 0, -np.log10(tot), np.inf)
        br = lam / tot
    lt[bad] = np.nan
    return lt, br


def wpct(x, w, qs):
    """Row-wise weighted percentiles."""
    out = np.full((x.shape[0], len(qs)), np.nan)
    for i in range(x.shape[0]):
        ok = np.isfinite(x[i]) & (w[i] > 0)
        if ok.sum() < 5:
            continue
        o = np.argsort(x[i, ok])
        xs, ws = x[i, ok][o], w[i, ok][o]
        c = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
        out[i] = np.interp(qs, c, xs)
    return out


def sigmas(fits, test: pd.DataFrame | None):
    """Residual σ of each formula = max(in-sample rms, extrapolation rms) where a test exists."""
    sa, ss = {}, {}
    for k in ALPHA_VARIANTS:
        v = fits["alpha"][k]["rms"]
        if test is not None and (test.formula == f"α-{k}").any():
            v = max(v, float(test.loc[test.formula == f"α-{k}", "rms"].iloc[0]))
        sa[k] = v
    for key, f in fits["sf"].items():
        v = f["rms"]
        if test is not None and (test.formula == f"SF[{key}]").any():
            t = test.loc[test.formula == f"SF[{key}]"].iloc[0]
            if t.n >= 3:
                v = max(v, float(t.rms))
        ss[key] = v
    return dict(A=sa, SF=ss)


def ensemble(Z, A, fits, sig, qsig, K=300, seed=1, chains=None):
    """Monte Carlo over all chains/variants. Returns a summary DataFrame + the samples per chain."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z)
    A = np.asarray(A)
    n = len(Z)
    chains = [c for c in (chains or list(CHAINS)) if sf_variants(c, fits)]
    LT, W, BR, CH, PART = [], [], [], {}, {}
    for c in chains:
        vs = [(a, s) for a in ALPHA_VARIANTS for s in sf_variants(c, fits)]
        lts, brs = [], []
        for a, s in vs:
            parts = variant_logT(c, a, s, Z, A, fits, sig, qsig, K, rng)
            lt, br = combine(parts)
            lts.append(lt)
            brs.append(br)
            for m in MODES:
                PART.setdefault(m, []).append(parts[m])
        lt = np.concatenate(lts, axis=1)                    # (n, V*K)
        br = np.concatenate(brs, axis=2)
        valid = np.isfinite(lt) | (lt == np.inf)
        nv = np.zeros(n)
        for j in range(len(vs)):
            nv += np.all(valid[:, j * K:(j + 1) * K], axis=1)
        w = np.where(valid, 1.0 / (K * np.maximum(nv, 1))[:, None], 0.0)
        w[nv == 0] = 0.0
        LT.append(lt)
        W.append(w)
        BR.append(br)
        CH[c] = (lt, w, br)
    lt = np.concatenate(LT, axis=1)
    w = np.concatenate(W, axis=1)
    br = np.concatenate(BR, axis=2)
    lt_c = np.where(np.isinf(lt), 40.0, lt)                     # "stable" (all channels closed) ⇒ 1e40 s
    pc = wpct(np.where(w > 0, lt_c, np.nan), w, [0.025, 0.16, 0.5, 0.84, 0.975])
    wsum = w.sum(axis=1)
    res = pd.DataFrame(dict(Z=Z, A=A, N=A - Z, n_chains=[sum(CH[c][1][i].sum() > 0 for c in chains) for i in range(n)],
                            logT_p025=pc[:, 0], logT_p16=pc[:, 1], logT_p50=pc[:, 2], logT_p84=pc[:, 3],
                            logT_p975=pc[:, 4]))
    for m in MODES:
        pm = np.concatenate(PART[m], axis=1)
        pm = np.where(np.isinf(pm), 40.0, pm)
        pp = wpct(np.where(w > 0, pm, np.nan), w, [0.16, 0.5, 0.84])
        res[f"logT{m}_p16"], res[f"logT{m}_p50"], res[f"logT{m}_p84"] = pp[:, 0], pp[:, 1], pp[:, 2]
    for k, m in enumerate(MODES):
        with np.errstate(invalid="ignore"):
            res[f"b_{m}"] = np.nansum(np.where(w > 0, br[k], 0) * w, axis=1) / np.where(wsum > 0, wsum, np.nan)
    res["mode"] = res[[f"b_{m}" for m in MODES]].fillna(-1).idxmax(axis=1).str[2:].where(wsum > 0)
    for c in chains:
        l_, w_, _ = CH[c]
        res[f"med_{c}"] = wpct(np.where(w_ > 0, np.where(np.isinf(l_), 40.0, l_), np.nan), w_, [0.5])[:, 0]
    return res


# ============================================================================ Monte Carlo decay chains
def chain_mc(Z0, A0, fits, sig, qsig, n=3000, seed=7, tmax_log=15.0):
    """Simulate decay chains: each history draws one model chain + variant; at each step
    new noise is drawn, the channel is chosen by λ_i/Σλ and the time is exponential. Stops at SF, Z < 100 or T½ > 10^tmax_log s."""
    rng = np.random.default_rng(seed)
    paths, totals, rows = Counter(), [], []
    chains = [c for c in CHAINS if np.isfinite(model_q(CHAINS[c]["mass"], [Z0], [A0])["Qa"][0])
              and any(np.isfinite(bf_lookup(k.split("|")[0], [Z0], [A0])[0]) for k in sf_variants(c, fits))]
    for _ in range(n):
        c = chains[rng.integers(len(chains))]
        a = ALPHA_VARIANTS[rng.integers(2)]
        svs = [k for k in sf_variants(c, fits) if np.isfinite(bf_lookup(k.split("|")[0], [Z0], [A0])[0])]
        s = svs[rng.integers(len(svs))]
        Z, A, t = Z0, A0, 0.0
        path = [f"{A}{nd.symbol(Z)}"]
        for _step in range(14):
            sv = s if np.isfinite(bf_lookup(s.split("|")[0], [Z], [A])[0]) else next(
                (x for x in svs if np.isfinite(bf_lookup(x.split("|")[0], [Z], [A])[0])), None)
            if sv is None:
                path.append("(end of table)")
                break
            p = variant_logT(c, a, sv, np.array([Z]), np.array([A]), fits, sig, qsig, 1, rng)
            L = np.array([p[m][0, 0] for m in MODES])
            if np.any(np.isnan(L)):
                path.append("(end of table)")
                break
            lam = np.where(np.isfinite(L), LN2 * 10.0 ** (-np.where(np.isfinite(L), L, 0)), 0.0)
            if lam.sum() == 0 or -np.log10(lam.sum() / LN2) > tmax_log:
                path.append("(T > 3·10⁷ y)")
                break
            k = rng.choice(4, p=lam / lam.sum())
            t += rng.exponential(1 / lam.sum())
            m = MODES[k]
            if m == "SF":
                path.append("SF")
                break
            Z, A = {"A": (Z - 2, A - 4), "EC": (Z - 1, A), "Bm": (Z + 1, A)}[m]
            path.append(f"{MODE_LABEL[m]} {A}{nd.symbol(Z)}")
            if Z < 100:
                break
        key = " → ".join(path)
        paths[key] += 1
        totals.append(t)
        rows.append(dict(chain=c, alpha=a, sf=s, path=key, t_total=t, length=len(path) - 1))
    df = pd.DataFrame(rows)
    top = (df.groupby("path").agg(p=("path", "size"), t_med=("t_total", "median"))
           .assign(p=lambda x: x.p / n).sort_values("p", ascending=False).reset_index())
    return top, df


# ============================================================================ magic numbers: shell gaps
def shell_gaps() -> pd.DataFrame:
    rows = []
    for name, M in nd.mass_tables().items():
        if name == "HFB-24":
            continue
        for Z in range(104, 130, 2):
            for N in range(152, 200, 2):
                def m(z, n):
                    return float(M.get((z, z + n), np.nan))
                s2n = m(Z, N - 2) + 2 * nd.ME_N - m(Z, N)
                s2n1 = m(Z, N) + 2 * nd.ME_N - m(Z, N + 2)
                s2p = m(Z - 2, N) + 2 * nd.ME_P - m(Z, N)
                s2p1 = m(Z, N) + 2 * nd.ME_P - m(Z + 2, N)
                rows.append(dict(model=name, Z=Z, N=N, d2n=s2n - s2n1, d2p=s2p - s2p1))
    return pd.DataFrame(rows)


def magic_summary(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, d in g.groupby("model"):
        r = dict(model=m)
        for Z in (108, 114, 120):
            x = d[(d.Z == Z) & (d.N >= 166)].dropna(subset=["d2n"])
            if len(x):
                b = x.loc[x.d2n.idxmax()]
                r[f"N_magic(Z={Z})"] = int(b.N)
                r[f"d2n(Z={Z},N=184)"] = float(x.loc[x.N == 184, "d2n"].iloc[0]) if (x.N == 184).any() else np.nan
        x = d[(d.Z == 108) & (d.N >= 156) & (d.N <= 170)].dropna(subset=["d2n"])
        if len(x):
            r["N_def(Z=108)"] = int(x.loc[x.d2n.idxmax(), "N"])
        for N in (172, 184):
            x = d[(d.N == N) & (d.Z >= 108)].dropna(subset=["d2p"])
            if len(x):
                b = x.loc[x.d2p.idxmax()]
                r[f"Z_magic(N={N})"] = int(b.Z)
                for Z in (114, 120, 126):
                    v = x.loc[x.Z == Z, "d2p"]
                    r[f"d2p(Z={Z},N={N})"] = float(v.iloc[0]) if len(v) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ production line (neutron deficit)
ACTINIDE_TARGETS = ("238U", "237Np", "242Pu", "244Pu", "243Am", "245Cm", "248Cm", "249Bk", "249Cf", "251Cf", "254Es")


def production_routes(goals) -> pd.DataFrame:
    nb = nd.load_nubase()
    nb = nb.reset_index(drop=True)
    stable = nb[np.isinf(nb.T12_s)]
    heaviest_stable = stable.groupby("Z").A.max()
    longlived = nb[(nb.T12_s > 3.15576e7 * 1e5)].groupby("Z").A.max()
    nb = nb.set_index(["Z", "A"], drop=False)      # heaviest isotope with T > 10^5 y
    rows = []
    for Zg, Ag in goals:
        for t in ACTINIDE_TARGETS:
            Zt, At = nd.parse_nuclide(t)
            Zp = Zg - Zt
            if Zp < 6 or Zp not in heaviest_stable.index:
                continue
            Ap = int(max(heaviest_stable[Zp], longlived.get(Zp, 0)))
            Acn = Ap + At
            Ap_need = Ag + 3 - At
            r = nb.loc[(Zp, Ap_need)] if (Zp, Ap_need) in nb.index else None
            rows.append(dict(goal=f"{Ag}{nd.symbol(Zg)}", Z=Zg, N_goal=Ag - Zg, target=t,
                             beam_best=f"{Ap}{nd.symbol(Zp)}", N_CN=Acn - Zg, N_after_3n=Acn - 3 - Zg,
                             N_deficit_3n=(Ag - Zg) - (Acn - 3 - Zg),
                             beam_needed_3n=f"{Ap_need}{nd.symbol(Zp)}", extra_n_vs_stable=Ap_need - Ap,
                             beam_needed_T12_s=(float(r.T12_s) if r is not None else np.nan),
                             beam_needed_known=bool(r is not None and r.year is not None and not pd.isna(r.year))))
    return pd.DataFrame(rows).sort_values(["goal", "N_deficit_3n"])


# ============================================================================ main
TARGETS = [
    (114, 298, "²⁹⁸Fl (Z=114, N=184): doubly magic in macro-micro models"),
    (120, 304, "³⁰⁴120 (Z=120, N=184): doubly magic in RMF/Skyrme"),
    (126, 310, "³¹⁰126 (Z=126, N=184): doubly magic in some Skyrme forces"),
    (120, 292, "²⁹²120 (Z=120, N=172): doubly magic in RMF"),
    (112, 296, "²⁹⁶Cn (Z=112, N=184)"),
    (110, 294, "²⁹⁴Ds (Z=110, N=184)"),
    (112, 291, "²⁹¹Cn (Karpov+ 2012: ~100 y)"),
    (112, 293, "²⁹³Cn (Karpov+ 2012: ~100 y)"),
    (108, 270, "²⁷⁰Hs (Z=108, N=162): deformed doubly magic, MEASURED"),
    (114, 290, "²⁹⁰Fl (N=176): heaviest Fl from ⁴⁸Ca+²⁴⁴Pu (2n)"),
    (119, 295, "²⁹⁵119: 4n product of ⁵⁰Ti+²⁴⁹Bk"),
    (119, 296, "²⁹⁶119: 3n product of ⁵⁰Ti+²⁴⁹Bk"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=300)
    ap.add_argument("--nchain", type=int, default=3000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    # 1) data
    d = exp_table()
    d.to_csv(OUT / "exp_decay_Z90plus.csv", index=False, float_format="%.6g")
    qsig = q_sigma()
    pd.DataFrame(qsig).T.to_csv(OUT / "q_sigma.csv", float_format="%.4f")
    print("Data: ", len(d), "ground states with Z≥90 and a measured T½; model Q errors:")
    print(pd.DataFrame(qsig).T.round(3).to_string())

    # 2) formula-level extrapolation tests (experimental Q and branchings)
    #    (a) in N — the direction of the extrapolation to N = 184: calibrate N < N_CUT, test N ≥ N_CUT
    #    (b) in Z: calibrate Z ≤ 103, test Z ≥ 104 (for reference)
    fN = calibrate(sel=lambda x: x[x.N < N_CUT])
    ftN = formula_test(fN, d[d.N >= N_CUT])
    fZ = calibrate(sel=lambda x: x[x.Z <= 103])
    ftZ = formula_test(fZ, d[d.Z >= 104])
    ft = ftN.merge(ftZ, on="formula", how="outer", suffixes=("_N", "_Z"))
    ft.to_csv(OUT / "formula_extrapolation_test.csv", index=False, float_format="%.3f")
    accepted = screen_sf(ftN)
    print(f"\nFormula extrapolation tests (experimental Q). _N: fit N<{N_CUT} → test N≥{N_CUT}; _Z: fit Z≤103 → test Z≥104")
    print(ft.round(2).to_string(index=False))
    print("SF combinations kept (|bias_N| ≤ 3, rms_N ≤ 3.5 orders):", accepted)

    # 3) end-to-end test: calibrate N < N_CUT, MODEL Q, compare with the measured total T½ for Z ≥ 104
    fN["accepted"] = accepted
    sig_N = sigmas(fN, ftN)
    kn = d[(d.Z >= 104)].copy()
    vchains = [c for c in CHAINS
               if np.mean(is_embedded(CHAINS[c]["mass"], kn.Z, kn.A) | is_embedded(CHAINS[c]["mass"], kn.Z - 2, kn.A - 4)) < 0.05]
    print("Chains used in the end-to-end test (no embedded measured masses):", vchains)
    ens_v = ensemble(kn.Z.to_numpy(), kn.A.to_numpy(), fN, sig_N, qsig, K=args.K, seed=3, chains=vchains)
    v = kn.reset_index(drop=True).join(ens_v.drop(columns=["Z", "A", "N"]))
    v["logT_exp"] = np.log10(v["T12"])
    v["resid"] = v.logT_p50 - v.logT_exp
    v["in68"] = (v.logT_exp >= v.logT_p16) & (v.logT_exp <= v.logT_p84)
    v["in95"] = (v.logT_exp >= v.logT_p025) & (v.logT_exp <= v.logT_p975)
    v["out_of_sample"] = v.N >= N_CUT
    v.to_csv(OUT / "validation_endtoend.csv", index=False, float_format="%.4g")
    summ = {}
    for lab, m in (("Z>=104 (all)", np.ones(len(v), bool)), (f"N>={N_CUT} (out of sample)", v.out_of_sample.to_numpy())):
        vv = v[m].dropna(subset=["resid"])
        summ[lab] = dict(n=int(len(vv)), bias=float(vv.resid.mean()), rms=float(np.sqrt((vv.resid ** 2).mean())),
                         cover68=float(vv.in68.mean()), cover95=float(vv.in95.mean()))
    per_chain = {c: float(np.sqrt(np.nanmean((v[f"med_{c}"] - v.logT_exp) ** 2)))
                 for c in vchains if f"med_{c}" in v}
    print("\nEnd-to-end test (model Q):", json.dumps(summ, ensure_ascii=False))
    print("rms per chain (Z≥104):", {k: round(x, 2) for k, x in per_chain.items()})

    # 4) final calibration on all data; keep the screened SF combinations; σ = max(in-sample, N extrapolation)
    fits = calibrate()
    fits["accepted"] = accepted
    sig = sigmas(fits, ftN)
    fsum = dict(alpha=fits["alpha"], sf=fits["sf"], accepted=accepted,
                logft={k: fits["logft"][k] for k in ("mu", "sd", "mean", "std", "n")},
                sigma=sig, N_CUT=N_CUT, validation=dict(summary=summ, per_chain_rms=per_chain, chains=vchains))
    (OUT / "fits.json").write_text(json.dumps(fsum, indent=1, ensure_ascii=False, default=float))
    fits["logft"]["table"].to_csv(OUT / "logft_calibration.csv", index=False, float_format="%.4g")
    print("\nFinal calibration: α", {k: (round(f.get("r0", np.nan), 3), round(f["rms"], 2)) for k, f in fits["alpha"].items()},
          "\nSF", {k: (round(f["rms"], 2), f["n"]) for k, f in fits["sf"].items() if k in accepted},
          "\nlog ft", round(fits["logft"]["mu"], 2), "±", round(fits["logft"]["sd"], 2), "n=", fits["logft"]["n"],
          "\nσ used in the Monte Carlo:", {k: {kk: round(x, 2) for kk, x in vv_.items()} for k, vv_ in sig.items()})

    # 5) map of the island
    ZZ, AA = [], []
    for Z in range(100, 127):
        for N in range(144, 201):
            ZZ.append(Z)
            AA.append(Z + N)
    grid = ensemble(np.array(ZZ), np.array(AA), fits, sig, qsig, K=args.K, seed=11)
    nb = nd.load_nubase()
    grid["known"] = [nd.is_known(z, a) for z, a in zip(grid.Z, grid.A)]
    grid["logT_exp"] = [np.log10(nb.loc[(z, a), "T12_s"]) if (z, a) in nb.index and k and
                        np.isfinite(nb.loc[(z, a), "T12_s"]) and not nb.loc[(z, a), "T12_est"] else np.nan
                        for z, a, k in zip(grid.Z, grid.A, grid.known)]
    grid.to_csv(OUT / "island_map.csv", index=False, float_format="%.4g")

    # 6) target nuclei
    tz = np.array([t[0] for t in TARGETS])
    ta = np.array([t[1] for t in TARGETS])
    tg = grid.set_index(["Z", "A"]).loc[list(zip(tz, ta))].reset_index()
    tg.insert(2, "label", [t[2] for t in TARGETS])
    tg.to_csv(OUT / "targets.csv", index=False, float_format="%.4g")
    print("\nTarget nuclei (log10 T½/s: median [16–84 %]; main channel):")
    for _, r in tg.iterrows():
        print(f"  {r.label:55s} {r.logT_p50:7.2f} [{r.logT_p16:6.2f}, {r.logT_p84:6.2f}]  {r['mode']}  "
              f"Tα {r.logTA_p50:6.2f} [{r.logTA_p16:6.2f},{r.logTA_p84:6.2f}]  Tsf {r.logTSF_p50:6.2f} [{r.logTSF_p16:6.2f},{r.logTSF_p84:6.2f}] "
              + " ".join(f"{c}={r[f'med_{c}']:.1f}" for c in CHAINS if np.isfinite(r[f'med_{c}'])))

    # summit of the island: Z ≥ 104, outside the known region
    sm = grid[(grid.Z >= 104)].copy()
    top = sm.sort_values("logT_p50", ascending=False).head(15)
    top.to_csv(OUT / "island_summit.csv", index=False, float_format="%.4g")
    summit_by_chain = {c: sm.loc[sm[f"med_{c}"].idxmax(), ["Z", "A", f"med_{c}"]].tolist()
                       for c in CHAINS if sm[f"med_{c}"].notna().any()}
    print("\nSummit of the island (ensemble median):")
    print(top[["Z", "A", "N", "logT_p16", "logT_p50", "logT_p84", "mode", "known"]].round(2).to_string(index=False))
    print("Summit per chain:", summit_by_chain)
    (OUT / "summit_by_chain.json").write_text(json.dumps(summit_by_chain, default=float))

    # 7) shell gaps / magic numbers
    g = shell_gaps()
    g.to_csv(OUT / "shell_gaps.csv", index=False, float_format="%.4g")
    ms = magic_summary(g)
    ms.to_csv(OUT / "magic_summary.csv", index=False, float_format="%.3f")
    print("\nMagic numbers from the shell gaps δ2n, δ2p:")
    print(ms.round(2).to_string(index=False))

    # 8) Monte Carlo decay chains
    for Z0, A0 in ((114, 298), (120, 304), (112, 296)):
        topc, dfc = chain_mc(Z0, A0, fits, sig, qsig, n=args.nchain)
        topc.to_csv(OUT / f"chain_{A0}{nd.symbol(Z0)}.csv", index=False, float_format="%.4g")
        print(f"\nDecay chains of {A0}{nd.symbol(Z0)} (top 6):")
        print(topc.head(6).to_string(index=False))

    # 9) production line
    pr = production_routes([(114, 298), (120, 304), (112, 296)])
    pr.to_csv(OUT / "production_routes.csv", index=False, float_format="%.4g")
    print("\nFusion production line (3n channel):")
    print(pr.groupby("goal").head(4).to_string(index=False))


if __name__ == "__main__":
    main()
