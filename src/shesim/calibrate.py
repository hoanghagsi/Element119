"""Bayesian calibration of σ_ER = σ_cap · P_CN · W_sur on all measured SHE cross sections and upper limits.

Model (one per combination {Z-trend} × {CCFULL potential} × {mass/barrier set} × {evaporation model}):

  log10 σ_xn(E) = log10 σ_cap(E_cm) + log10 W_xn(E*; θ) + log10 f(E*) + log10 P0_r
  log10 P0_r    = α + β (x_m − 0.80) + η (E* − E*_B − 5 MeV) + δ_r,   δ_r ~ N(0, τ²)   (random effect)
  f(E*) = 1/(1 + exp[(E*_B − E*)/Δ]) with Δ free; η: empirical tilt (the excitation functions of the model are
  too steep without it: residuals −0.5 dex below the barrier, +0.2 dex 6–20 MeV above).
  P0_r is not capped at 1: it is an effective normalisation that also absorbs errors of σ_cap and W_sur
  (shesim.predict uses the same uncapped form, for consistency).

  E* = E_cm + Q with, by default, KEWPIE2's own Q of the set (combine_xs.QK; --qsource screen restores the
  reaction_screen Q of v1, which is 0.50–0.75 MeV higher).

  θ = (ΔB_f, E_d, a_f/a_n): global shift of the set's fission barriers, shell-damping energy, level-density ratio.
  Evaporation models:
    WE: W_xn(E*; θ) from a polynomial emulator trained on Weisskopf–Ewing KEWPIE2 runs (Emulator);
    HF: Hauser–Feshbach with one more parameter, KEWPIE2's moment-of-inertia factor I (0.4 = default, 1 = rigid
        sphere): log10 W_HF(θ, I) = log10 W_WE(θ) + D(θ, I), D fitted on the HF design (HFEmulator):
        --hf-emu gp (default): universal kriging, linear mean + squared-exponential GP whose four length scales
        and nugget are shared by all (reaction, xn, E*) and chosen by leave-one-out; quad: full quadratic in
        (ΔB, E_d, a_f/a_n, 1/I) as before. On the first 22 HF design points the quadratic had a LOO error of
        0.8 dex median.
  --emu v1: design D.. over DESIGN_V1; v2: designs D.. and W.. over the wider DESIGN;
        v3: D.., W.. and X.. over the sensitivity box DESIGN_V3 (WE only).

Likelihood:
  * measured points: log10 σ_exp ~ N(model + δ_r, s_i² + σ_pt² + s_emu²), s_i from the asymmetric Poisson errors;
  * upper limits: Poisson probability of zero events, exp(−σ_model/σ_lim), σ_lim taken as the one-event
    sensitivity; channel "xn" = sum of 1n–5n; when no energy is published, the maximum over E* is used (the
    experiment is assumed to have run near the optimum);
  * δ_r integrated out per reaction: analytically for the Gaussian part, by Gauss–Hermite for the limits.
Priors: uniform on the emulator box for θ (and on HF_DESIGN for I), α ∈ [−12, 3], β ∈ [−150, 100], τ ∈ [0.05, 3],
  σ_pt ∈ [0.02, 1]; option --pcn-prior adds log10 P0(x_m = 0.78) ~ N(−1.0, 0.6²) from measured P_CN of
  ⁴⁸Ca+actinide reactions (all ≥ 10⁻² at E* ≈ 40–50 MeV, Loveland et al. compilation, arXiv:1306.3952).
Z/N trends (option --trends; all are fitted and compared by their evidence):
  none: as above; pcnZ: log10 P0_r += g (Z_CN − 115); bfZ: barrier shift of reaction r = ΔB_f + g (Z_CN − 115);
  bfZN: barrier shift = ΔB_f + g (Z_CN − 115) + h (N_CN − 177), h in MeV per neutron (a positive x_m slope
  of the first calibration most likely stands for an N-dependence of the barrier errors).
  Motivation for the Z terms: with a single x_m term the residuals of the ⁴⁸Ca series fall by ≈ 0.9 dex per unit of
  Z_CN while the Z_CN = 116 series (⁴⁸Ca+²⁴⁸Cm, ⁵⁰Ti+²⁴²˒²⁴⁴Pu, ⁵⁴Cr+²³⁸U) is flat in x_m.
P_CN model FBD (evaporation labels "WE+FBD", "HF+FBD", e.g. --evap WE,HF,WE+FBD,HF+FBD): the α, β, Δ, η form is
  replaced by the fusion-by-diffusion ⟨P_fus⟩ (shesim.pcn_fbd) with free injection-point parameters
  s_inj = s0 − k (E_cm − B0); the barrier shift ΔB_r enters both W_sur and the FBD saddle energy. With --pcn-prior:
  log10 ⟨P_fus⟩(⁴⁸Ca+²⁴⁴Pu, E* = 45 MeV) ~ N(−1.0, 0.6²).
Evidence Z_c by nested sampling (dynesty); Bayesian model averaging with weights ∝ Z_c.

Run:  python -m shesim.calibrate [--pcn-prior] [--prelim] [--loo] [--emu v1|v2] [--qsource kewpie|screen]
                                 [--evap WE,HF] [--hf-emu gp|quad] [--trends ...] [--name NAME] [-j N]
Out:  results/calib/<name>/{evidence.csv, posterior_<model>.npy, fit_points.csv, loo.csv, loo_summary.csv,
      settings.json}
"""
from __future__ import annotations

import argparse
import json
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import nuclear_data as nd
from . import pcn_fbd
from . import combine_xs as _cx
from .combine_xs import (CAP_VARIANTS, QCOL, QK, add_model_q, auth_dq, data_ecm, f_energy, interp_cap,  # noqa: F401
                         measured_points, row_dq)
from .run_kewpie2 import BASE, DESIGN, DESIGN_V1, DESIGN_V3, HF_DESIGN

PH = nd.ROOT / "results" / "physics"
CAL = nd.ROOT / "results" / "calib"
SETS = list(QCOL)
HF_SETS = ["WS4+BFWS4"]            # sets with an HF design (kewpie2_wsur_hfdesign.csv)
EGRID = np.arange(25.0, 57.0)
S_EMU = 0.05                       # dex, floor of the emulator error (per-point LOO error is used when larger)
EMU_FILES = {"v1": ["kewpie2_wsur_design.csv"], "v2": ["kewpie2_wsur_design.csv", "kewpie2_wsur_design2.csv"],
             "v3": ["kewpie2_wsur_design.csv", "kewpie2_wsur_design2.csv", "kewpie2_wsur_design3.csv"]}
BOXES = {"v1": DESIGN_V1, "v2": DESIGN, "v3": DESIGN_V3}
# Prior lower bound of E_d (MeV). KEWPIE2 stops without output when the Ignatyuk level density turns negative,
# i.e. when E_d < |δW| of a nucleus in the cascade: FRDM95 and KTUY (δW down to −8.7 MeV) fail at every design
# point with E_d ≤ 9.9 for some reactions, never at E_d ≥ 10.1; WS4 never fails. The design keeps E_d ≥ 8 for
# the fit near the edge; the prior starts at 10 MeV for every set, so all models share one prior.
ED_MIN = 10.0
CFG = dict(emu="v2", qsource="kewpie", hfemu="gp", xb=False, pois=0, eplace="v1")
BOX = dict(DESIGN)
PRIOR = dict(dB=BOX["dB"], Ed=(max(BOX["Ed"][0], ED_MIN), BOX["Ed"][1]), afan=BOX["afan"], alpha=(-12.0, 3.0), beta=(-150.0, 100.0),
             tau=(0.05, 3.0), spt=(0.02, 1.0), Delta=(2.0, 12.0), eta=(-0.3, 0.3))
ID, IE, IG = 7, 8, 9                # indices of Δ (width of f(E*), MeV), η (dex/MeV) and the first trend slope g
E_TILT = 5.0                        # MeV above the Bass barrier where the η tilt is zero
PNAMES = list(PRIOR)
PCN_PRIOR = (-1.0, 0.6, 0.78, 114)  # mean, sd of log10 P0 at x_m = 0.78, Z_CN = 114 (⁴⁸Ca + Pu)
Z0, N0 = 115, 177                   # reference Z_CN and N_CN of the trend terms
TRENDS = {"none": [], "pcnZ": [("g", (-3.0, 3.0))], "bfZ": [("g", (-1.0, 1.0))],
          "bfZN": [("g", (-1.0, 1.0)), ("h", (-0.5, 0.5))]}      # prior ranges: dex/Z, MeV/Z, MeV/neutron
BF_TRENDS = ("bfZ", "bfZN")
# P_CN model "FBD" (evaporation label "WE+FBD" / "HF+FBD"): log10 P_CN = log10 ⟨P_fus⟩_FBD(s0, k, ΔB_r) + δ_r
# [+ g (Z_CN − 115) for pcnZ] replaces α, β, Δ, η (shesim.pcn_fbd); the published hot-fusion fit is s0 = 3.29 fm,
# k = 0.196 fm/MeV with other input tables, hence the wide box.
PRIOR_FBD = dict(s0=(-3.0, 6.0), k=(0.0, 0.5))
# Optional fissility-dependent shift of the fusion barrier (option --xb, sensitivity variants only): the barrier of
# f(E*) moves from the Bass value E*_B to E*_B + xb·(x_m − XB_REF)/0.01, i.e. xb MeV per 0.01 of mean fissility,
# zero near ⁴⁸Ca+Pu. The η tilt keeps the Bass reference (shifting it would only add a term linear in x_m, which
# β absorbs). Motivation: ⁵⁰Ti+²⁴²Pu falls by ×10 from E* = 41 to 36 MeV (PRC 113, 014614),
# which the Bass barrier (E*_B ≈ 34 MeV) cannot produce ("extra push" of heavier projectiles). Not with FBD.
XB_REF = 0.78
PRIOR_XB = (-2.0, 4.0)
FBD_PRIOR_REF = ("48Ca+244Pu", 45.0)   # --pcn-prior for FBD: log10 ⟨P_fus⟩ of this reaction at this E* ~ N(−1.0, 0.6²)


def evap_base(evap):
    """Evaporation model of a model label: "WE", "HF" (labels "WE+FBD", "HF+FBD" use the FBD P_CN model)."""
    return evap.split("+")[0]


def is_fbd(evap):
    return evap.endswith("+FBD")


def needs_hf(evaps):
    return any(evap_base(e) == "HF" for e in evaps)


def set_config(emu="v2", qsource="kewpie", hfemu="gp", xb=False, pois=0, eplace="v1"):
    """Emulator version (box and training files), Q source, HF correction emulator (gp or quad), the optional
    fissility-dependent barrier shift (xb), the optional Poisson likelihood for points with at most `pois`
    events (0 = off) and the energy placement of the data (combine_xs.EPLACE: "v1" production, "auth" sensitivity
    variant); call before building emulators or problems."""
    CFG.update(emu=emu, qsource=qsource, hfemu=hfemu, xb=bool(xb), pois=int(pois or 0), eplace=eplace or "v1")
    _cx.EPLACE["mode"] = CFG["eplace"]
    BOX.clear()
    BOX.update(BOXES[emu])
    PRIOR.update(dB=BOX["dB"], Ed=(max(BOX["Ed"][0], ED_MIN), BOX["Ed"][1]), afan=BOX["afan"])


def qcol(st):
    return QK[st] if CFG["qsource"] == "kewpie" else QCOL[st]


_FBD_STATIC = {}


def fbd_static(rx, st, scr):
    """FBD statics of reaction rx for set st (cached); B0 of Świątecki et al. from the reaction screen."""
    if (rx, st) not in _FBD_STATIC:
        _FBD_STATIC[(rx, st)] = pcn_fbd.statics(rx, st, B0=scr.loc[rx, "B0_SW"])
    return _FBD_STATIC[(rx, st)]


def log10_f(u, D):
    """log10 f(E*) with u = E*_B − E*: f = 1/(1 + exp(u/Δ)) (Zagrebaev & Greiner 2008, Δ free here)."""
    return -np.logaddexp(0.0, np.asarray(u) / D) / np.log(10)


def pnames(trend, evap="WE"):
    base = ["dB", "Ed", "afan", "s0", "k", "tau", "spt"] if is_fbd(evap) else PNAMES
    return (base + [n for n, _ in TRENDS[trend]] + (["inertia"] if evap_base(evap) == "HF" else [])
            + (["xb"] if CFG["xb"] and not is_fbd(evap) else []))


def prior(trend, evap="WE"):
    return dict(PRIOR, **PRIOR_FBD, **dict(TRENDS[trend]), xb=PRIOR_XB,
                **({"inertia": HF_DESIGN["inertia"]} if evap_base(evap) == "HF" else {}))


def model_tag(trend, var, st, evap="WE"):
    return f"{trend}__{var}__{st}" + ("" if evap == "WE" else f"__{evap}")


GH_X, GH_W = np.polynomial.hermite.hermgauss(24)
GH_W = GH_W / np.sqrt(np.pi)
# Optional Poisson likelihood (option --poisson N, sensitivity variants only). A point with n ≤ N events (she_xs.csv)
# enters as P(n | λ), λ = n·10^(μ + δ + ε − y), with the model error ε ~ N(0, σ_emu² + σ_pt²) integrated by
# Gauss–Hermite (GHE nodes), instead of the log-normal N(y; μ + δ, s²) whose width comes from the quoted errors. The
# integral over δ_r is done exactly as before for the log-normal points and, for the Poisson points, by adaptive
# Gauss–Hermite around the log-normal conditional of δ_r: ∫ N(δ; 0, τ²) Π L_i dδ = Z_lognormal · E[Π L_i / N_i].
GHE_X, GHE_W = np.polynomial.hermite.hermgauss(12)
GHE_LW = np.log(GHE_W / np.sqrt(np.pi))
LOG_GH_W = np.log(GH_W)


def _event_counts(pts):
    """Number of events of each measured point (NaN if not transcribed), matched on (reaction, xn, σ)."""
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    xs = xs[xs.upper_limit == 0].copy()
    xs["reaction"] = xs.projectile + "+" + xs.target
    xs["xn"] = pd.to_numeric(xs.channel.str[0], errors="coerce")
    key = xs.groupby(["reaction", "xn", "sigma_pb"]).n_events.agg(["first", "nunique"])
    out = []
    for r in pts.itertuples():
        k = (r.reaction, r.xn, r.sigma_pb)
        if k in key.index:
            assert key.loc[k, "nunique"] <= 1, f"ambiguous event count for {k}"
            out.append(key.loc[k, "first"])
        else:
            out.append(np.nan)
    return np.array(out, float)


def pois_point_loglike(n, y, mu, se):
    """log ∫ Pois(n | n·10^(mu + ε − y)) N(ε; 0, se²) dε; arrays broadcast, the GH axis is appended last."""
    from scipy.special import gammaln
    e = np.sqrt(2.0) * np.asarray(se)[..., None] * GHE_X
    lam = np.asarray(n)[..., None] * 10.0 ** (np.asarray(mu - y)[..., None] + e)
    lp = np.asarray(n)[..., None] * np.log(lam) - lam - gammaln(np.asarray(n)[..., None] + 1.0)
    m = lp.max(axis=-1, keepdims=True)
    return (m + np.log(np.sum(np.exp(lp - m + GHE_LW), axis=-1, keepdims=True)))[..., 0]


# ----------------------------------------------------------------------------------------------- emulators
NFEAT = 23


def features(u: np.ndarray) -> np.ndarray:
    """Full cubic in (ΔB, E_d, a_f/a_n) plus ΔB⁴, ΔB³E_d, ΔB³a_f; u scaled to [−1, 1]. u: (..., 3) → (..., 23).
    Chosen by leave-one-out on the v1 design: median error 0.08 dex vs 0.15 (quadratic) and 0.11 (cubic)."""
    a, b, c = u[..., 0], u[..., 1], u[..., 2]
    one = np.ones_like(a)
    return np.stack([one, a, b, c, a * a, b * b, c * c, a * b, a * c, b * c,
                     a ** 3, b ** 3, c ** 3, a * a * b, a * a * c, a * b * b, a * c * c, b * b * c, b * c * c, a * b * c,
                     a ** 4, a ** 3 * b, a ** 3 * c], axis=-1)


def scale(theta: np.ndarray) -> np.ndarray:
    lo = np.array([BOX[k][0] for k in ("dB", "Ed", "afan")])
    hi = np.array([BOX[k][1] for k in ("dB", "Ed", "afan")])
    return 2 * (np.asarray(theta, float) - lo) / (hi - lo) - 1


NFEAT_HF = 15


def hf_features(u: np.ndarray, inertia) -> np.ndarray:
    """Full quadratic in (ΔB, E_d, a_f/a_n, 1/I), all scaled to [−1, 1]; 1/I because the rotational energy is ∝ 1/I.
    u: (..., 3), inertia: (...) → (..., 15)."""
    lo, hi = 1 / HF_DESIGN["inertia"][1], 1 / HF_DESIGN["inertia"][0]
    r = 2 * (1 / np.asarray(inertia, float) - lo) / (hi - lo) - 1
    a, b, c = u[..., 0], u[..., 1], u[..., 2]
    r = np.broadcast_to(r, a.shape)
    one = np.ones_like(a)
    return np.stack([one, a, b, c, r, a * a, b * b, c * c, r * r, a * b, a * c, a * r, b * c, b * r, c * r], axis=-1)


ETA_MIN = 1e-6                      # nugget floor of the GP correction (conditioning; KEWPIE2 is deterministic)
NLIN_HF = 5                         # linear mean of the GP correction: 1, ΔB, E_d, a_f/a_n, 1/I (scaled)


def hf_inputs(u: np.ndarray, inertia) -> np.ndarray:
    """Scaled (ΔB, E_d, a_f/a_n) and I → z = (ΔB, E_d, a_f/a_n, 1/I), all in [−1, 1]. u: (..., 3) → (..., 4)."""
    lo, hi = 1 / HF_DESIGN["inertia"][1], 1 / HF_DESIGN["inertia"][0]
    u = np.asarray(u, float)
    r = 2 * (1 / np.asarray(inertia, float) - lo) / (hi - lo) - 1
    return np.concatenate([u, np.broadcast_to(r, u.shape[:-1])[..., None]], axis=-1)


def _sqexp(Z1, Z2, ell):
    """Squared-exponential correlation, Z1 (..., 4), Z2 (n, 4) → (..., n)."""
    d = (Z1[..., None, :] - Z2) / ell
    return np.exp(-0.5 * np.sum(d * d, axis=-1))


def _lin(Z):
    return np.concatenate([np.ones(Z.shape[:-1] + (1,)), Z], axis=-1)


def _kriging_inverse(Z, ell, eta):
    """Inverse of the bordered universal-kriging matrix [[R + ηI, H], [Hᵀ, 0]] for design inputs Z (n, 4).
    With y the data: s = M⁻¹[:, :n] y gives (α, β), the prediction is k(z)ᵀα + h(z)ᵀβ and the leave-one-out
    residuals are α_i / (M⁻¹)_ii (Dubrule 1983, Math. Geol. 15, 687)."""
    n = len(Z)
    H = _lin(Z)
    M = np.zeros((n + NLIN_HF, n + NLIN_HF))
    M[:n, :n] = _sqexp(Z, Z, ell) + eta * np.eye(n)
    M[:n, n:] = H
    M[n:, :n] = H.T
    return np.linalg.inv(M)[:, :n]


def _fit_grid(X, P, min_pts):
    """Least squares per E* column of P (designs × E*), NaN rows dropped; returns coefficients, LOO rms, LOO max."""
    C = np.full((len(EGRID), X.shape[1]), np.nan)
    err, emax = np.full(len(EGRID), np.nan), np.full(len(EGRID), np.nan)
    for j, E in enumerate(EGRID):
        if E not in P.columns:
            continue
        y = P[E].values
        m = np.isfinite(y)
        if m.sum() < min_pts:
            continue
        Xm, ym = X[m], y[m]
        c, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        H = Xm @ np.linalg.pinv(Xm)
        r = (ym - Xm @ c) / np.clip(1 - np.diag(H), 1e-6, None)
        C[j], err[j], emax[j] = c, np.sqrt(np.mean(r ** 2)), np.abs(r).max()
    return C, err, emax


class Emulator:
    """log10 W_xn(E*) (Weisskopf–Ewing) on the integer E* grid, one least-squares polynomial per
    (reaction, set, xn, E*)."""

    def __init__(self):
        b = pd.read_csv(PH / "kewpie2_wsur_base.csv")
        b = b[b.tag == "base"].assign(dB=0.0, Ed=BASE["Ed"], afan=BASE["afan"])
        des = [pd.read_csv(PH / f, low_memory=False) for f in EMU_FILES[CFG["emu"]] if (PH / f).exists()]
        df = pd.concat([b] + des, ignore_index=True)
        df = df[df.Estar.isin(EGRID) & (df.xn <= 5)]
        df["lw"] = np.log10(df.Wsur.where(df.Wsur > 0))
        self.coef, self.err, self.cv = {}, {}, []
        for (rx, st, xn), g in df.groupby(["reaction", "set", "xn"]):
            p = g.pivot_table(index="tag", columns="Estar", values="lw", aggfunc="first")
            th = g.groupby("tag")[["dB", "Ed", "afan"]].first().loc[p.index].values
            X = features(scale(th))
            p.loc[:, p.isna().any(axis=0)] = np.nan                   # W = 0 for some design run: no fit at that E*
            C, err, emax = _fit_grid(X, p, 20)
            ref = p.loc["base"] if "base" in p.index else pd.Series(np.nan, index=p.columns)
            for j, E in enumerate(EGRID):
                if np.isfinite(err[j]):
                    self.cv.append(dict(reaction=rx, set=st, xn=xn, Estar=E, lw_ref=ref.get(E, np.nan),
                                        rms_loo=err[j], max_loo=emax[j]))
            self.coef[(rx, st, int(xn))] = C
            self.err[(rx, st, int(xn))] = err
        self.cv = pd.DataFrame(self.cv)

    def rows(self, rx, st, xn, Estar):
        """Coefficient rows linearly interpolated in E* (log W is linear in the coefficients)."""
        return _rows(self.coef.get((rx, st, int(xn))), Estar, NFEAT)

    def error(self, rx, st, xn, Estar):
        """Leave-one-out emulator error (dex) at E*, linearly interpolated."""
        e = self.err.get((rx, st, int(xn)))
        return np.nan if e is None else float(np.interp(Estar, EGRID, e))


def _rows(C, Estar, nf):
    Estar = np.atleast_1d(np.asarray(Estar, float))
    if C is None:
        return np.full((len(Estar), nf), np.nan)
    x = np.clip(Estar, EGRID[0], EGRID[-1] - 1e-9)
    i = np.floor(x - EGRID[0]).astype(int)
    w = (x - EGRID[i])[:, None]
    A = (1 - w) * C[i] + w * C[i + 1]
    A[(Estar < EGRID[0]) | (Estar > EGRID[-1])] = np.nan
    return A


class HFEmulator:
    """D = log10 W_HF − log10 W_WE as a function of (θ, I), fitted per (reaction, set, xn, E*) on the HF design.

    D_i uses the WE run at the same design point i, so the WE emulator error does not enter the fit; at use,
    log10 W_HF = Emulator + D and the two LOO errors add in quadrature.
    kind "gp": universal kriging (linear mean in z = hf_inputs + squared-exponential GP); the four length scales
    and the nugget (relative to the GP variance; the predictor does not depend on the variance) are shared by all
    columns and minimise the mean leave-one-out squared error over all columns. The predictor is linear in
    (β, α), so one coefficient row per column and the feature map [h(z), k(z, Z_design)] keep the structure of the
    quadratic (kind "quad", hf_features)."""

    def __init__(self, min_frac=0.8, kind=None):
        self.kind = kind or CFG.get("hfemu", "gp")
        df = pd.read_csv(PH / "kewpie2_wsur_hfdesign.csv", low_memory=False)
        df = df[df.Estar.isin(EGRID) & (df.xn <= 5)]
        df["lw"] = np.log10(df.Wsur.where(df.Wsur > 0))
        key = ["reaction", "set", "xn", "design"]
        hf = df[df.eva == "HF"].pivot_table(index=key, columns="Estar", values="lw", aggfunc="first")
        we = df[df.eva == "WE"].pivot_table(index=key, columns="Estar", values="lw", aggfunc="first")
        th = df.groupby("design")[["dB", "Ed", "afan", "inertia"]].first()
        self.ndesign = len(th)
        self.Z = hf_inputs(scale(th[["dB", "Ed", "afan"]].values), th.inertia.values)
        gp = self.kind == "gp"
        self.nf = NLIN_HF + self.ndesign if gp else NFEAT_HF
        self.min_pts = max((NLIN_HF if gp else NFEAT_HF) + 6, int(np.ceil(min_frac * self.ndesign)))
        blocks = {}
        for (rx, st, xn), g in hf.groupby(level=[0, 1, 2]):
            g = g.droplevel([0, 1, 2]).reindex(th.index)
            w = we.loc[(rx, st, xn)].reindex(th.index) if (rx, st, xn) in we.index else g * np.nan
            blocks[(rx, st, int(xn))] = (g - w.reindex(columns=g.columns)).reindex(columns=EGRID)
        self.ell, self.eta = (self._tune(blocks) if gp else (None, None))
        self.coef, self.err, self.cv = {}, {}, []
        X = hf_features(self.Z[:, :3], th.inertia.values)
        cache = {}
        for k, D in blocks.items():
            if gp:
                C, err, emax = self._fit_gp(D, cache)
            else:
                C, err, emax = _fit_grid(X, D, self.min_pts)
            for j, E in enumerate(EGRID):
                if np.isfinite(err[j]):
                    self.cv.append(dict(reaction=k[0], set=k[1], xn=k[2], Estar=E, D_med=np.nanmedian(D[E]),
                                        D_sd=np.nanstd(D[E]), rms_loo=err[j], max_loo=emax[j],
                                        n=int(np.isfinite(D[E]).sum())))
            self.coef[k] = C
            self.err[k] = err
        self.cv = pd.DataFrame(self.cv)
        self.sets = sorted({k[1] for k in self.coef})

    def _columns(self, blocks):
        """{mask bytes: (mask, Y (n_mask, n_columns))} over every column with enough finite points."""
        out = {}
        for D in blocks.values():
            V = D.values
            for j in range(V.shape[1]):
                m = np.isfinite(V[:, j])
                if m.sum() >= self.min_pts:
                    out.setdefault(m.tobytes(), (m, []))[1].append(V[m, j])
        return {k: (m, np.array(ys).T) for k, (m, ys) in out.items()}

    def _tune(self, blocks):
        from scipy.optimize import minimize
        cols = self._columns(blocks)
        ncol = sum(Y.shape[1] for _, Y in cols.values())
        if ncol == 0:
            return np.ones(4), 1e-3

        def mse(p):
            ell, eta = np.exp(p[:4]), max(np.exp(p[4]), ETA_MIN)
            tot = 0.0
            for m, Y in cols.values():
                Mi = _kriging_inverse(self.Z[m], ell, eta)
                n = int(m.sum())
                r = (Mi[:n] @ Y) / np.diag(Mi[:n])[:, None]
                tot += np.sum(r * r)
            return tot / ncol if np.isfinite(tot) else 1e30

        best = None
        for x0 in ([0.0, 0.0, 0.0, 0.0, np.log(1e-3)], [0.5, 0.5, 0.5, 0.5, np.log(1e-2)]):
            r = minimize(mse, np.array(x0), method="Nelder-Mead",
                         options=dict(maxiter=1500, xatol=1e-3, fatol=1e-6))
            if best is None or r.fun < best.fun:
                best = r
        p = np.clip(best.x, [np.log(0.05)] * 4 + [np.log(ETA_MIN)], [np.log(20.0)] * 4 + [np.log(1.0)])
        return np.exp(p[:4]), float(np.exp(p[4]))

    def _fit_gp(self, D, cache):
        C = np.full((len(EGRID), self.nf), np.nan)
        err, emax = np.full(len(EGRID), np.nan), np.full(len(EGRID), np.nan)
        V = D.values
        for j in range(len(EGRID)):
            m = np.isfinite(V[:, j])
            n = int(m.sum())
            if n < self.min_pts:
                continue
            kk = m.tobytes()
            if kk not in cache:
                cache[kk] = _kriging_inverse(self.Z[m], self.ell, self.eta)
            Mi = cache[kk]
            sol = Mi @ V[m, j]
            r = sol[:n] / np.diag(Mi[:n])
            alpha = np.zeros(self.ndesign)
            alpha[m] = sol[:n]
            C[j] = np.concatenate([sol[n:], alpha])
            err[j], emax[j] = np.sqrt(np.mean(r ** 2)), np.abs(r).max()
        return C, err, emax

    def features(self, u, inertia):
        """Feature map matching the coefficient rows: (..., 3) scaled θ and I → (..., nf)."""
        if self.kind != "gp":
            return hf_features(u, inertia)
        z = hf_inputs(u, inertia)
        return np.concatenate([_lin(z), _sqexp(z, self.Z, self.ell)], axis=-1)

    def rows(self, rx, st, xn, Estar):
        return _rows(self.coef.get((rx, st, int(xn))), Estar, self.nf)

    def error(self, rx, st, xn, Estar):
        e = self.err.get((rx, st, int(xn)))
        return np.nan if e is None else float(np.interp(Estar, EGRID, e))

    def describe(self):
        if self.kind != "gp":
            return "quadratic in (ΔB, E_d, a_f/a_n, 1/I)"
        return ("universal kriging, length scales (ΔB, E_d, a_f/a_n, 1/I) = "
                + ", ".join(f"{x:.2f}" for x in self.ell) + f" (scaled units), nugget {self.eta:.2e}")


# ----------------------------------------------------------------------------------------------- data
def load_data(prelim: bool):
    cap = pd.read_csv(PH / "ccfull_capture.csv")
    scr = add_model_q(pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction"))
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    # AW potential without a barrier (64Ni+238U: purely repulsive) ⇒ that CCFULL variant is meaningless; drop it
    meta = pd.read_csv(PH / "ccfull_meta.csv")
    bad = set(map(tuple, meta.loc[meta.hw.isna(), ["reaction", "variant"]].values))
    cap = cap[[(r, v) not in bad for r, v in zip(cap.reaction, cap.variant)]]
    rxs = sorted(set(cap.reaction) & set(scr.index))
    pts = measured_points(xs, scr, rxs)
    lim = xs[(xs.upper_limit == 1) & ((xs.preliminary == 0) | prelim)].copy()
    lim["reaction"] = lim.projectile + "+" + lim.target
    lim = lim[lim.reaction.isin(rxs)].reset_index(drop=True)
    # evidences are comparable only on identical data: drop limits of reactions lacking a CCFULL variant
    full = [r for r in rxs if all(((r, v) not in bad) for v in CAP_VARIANTS)]
    lim = lim[lim.reaction.isin(full)].reset_index(drop=True)
    return cap, scr, pts, lim


def model_list(trends, evaps, hemu=None):
    out = []
    for ev in evaps:
        sets = SETS if evap_base(ev) == "WE" else [s for s in HF_SETS if hemu is not None and s in hemu.sets]
        out += [(t, v, s, ev) for t in trends for v in CAP_VARIANTS for s in sets]
    return out


def common_points(emu, data, verbose=False, hemu=None, evaps=("WE",)):
    """Keep only measured points usable (inside emulator and CCFULL range) in every model."""
    cap, scr, pts, lim = data
    pts = pts.reset_index(drop=True).assign(_i=lambda d: np.arange(len(d)))
    ok = np.ones(len(pts), bool)
    for _, v, st, ev in {(None, v, s, e) for _, v, s, e in model_list(["none"], evaps, hemu)}:
        prob = Problem(emu, cap, scr, pts, lim.iloc[0:0], v, st, evap=ev, hemu=hemu)
        m = np.zeros(len(pts), bool)
        m[prob.pts._i.values.astype(int)] = True
        ok &= m
    if verbose and (~ok).any():
        print("points dropped (not usable in every combination):")
        print(pts.loc[~ok, ["reaction", "xn", "Ecm", "sigma_pb"]].to_string(index=False))
    return cap, scr, pts[ok].drop(columns="_i").reset_index(drop=True), lim


class Problem:
    """Pre-computed design matrices for one model (trend, cap variant, set, evaporation); fast log-likelihood.

    Parameter vector v = (dB, Ed, afan, alpha, beta, tau, spt, Delta, eta[, g[, h]][, inertia]):
      trend "pcnZ": log10 P0 gets + g·(Z_CN − 115)               (g in dex per unit of Z);
      trend "bfZ":  barrier shift of reaction r is dB + g·(Z_CN − 115) (g in MeV per unit of Z), i.e. the
                    error of the barrier table is allowed to drift with Z; the emulator is evaluated per reaction;
      trend "bfZN": as bfZ, plus h·(N_CN − 177) (MeV per neutron);
      evap "HF":    log10 W += D(θ_r, inertia) from the HF emulator.
    """

    def __init__(self, emu, cap, scr, pts, lim, var, st, pcn_prior=False, exclude=(), trend="none", evap="WE",
                 hemu=None):
        self.var, self.set, self.pcn_prior, self.trend, self.evap = var, st, pcn_prior, trend, evap
        self.names = pnames(trend, evap)
        self.ig = self.names.index("g") if "g" in self.names else None
        self.ih = self.names.index("h") if "h" in self.names else None
        self.iI = self.names.index("inertia") if evap_base(evap) == "HF" else None
        self.ixb = self.names.index("xb") if "xb" in self.names else None
        self.npois = None                           # set below if the Poisson likelihood is on (CFG["pois"] > 0)
        self.fbd = is_fbd(evap)
        self.hemu = hemu
        pr = prior(trend, evap)
        self.lo = np.array([pr[k][0] for k in self.names])
        self.hi = np.array([pr[k][1] for k in self.names])
        hf = evap_base(evap) == "HF"
        pts = pts[~pts.reaction.isin(exclude)]
        lim = lim[~lim.reaction.isin(exclude)]
        qc = qcol(st)
        rows, A, B, c0, ee, uu = [], [], [], [], [], []
        for _, p in pts.iterrows():
            Q = scr.loc[p.reaction, qc]
            Es = p.Ecm + Q
            a = emu.rows(p.reaction, st, p.xn, Es)[0]
            b = hemu.rows(p.reaction, st, p.xn, Es)[0] if hf else np.zeros(0)
            sc = interp_cap(cap, p.reaction, var, p.Ecm)
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.isfinite(sc) and sc > 0):
                continue
            if self.fbd and not np.isfinite(fbd_static(p.reaction, st, scr)["Bf"] + fbd_static(p.reaction, st, scr)["ESh"]):
                continue                                              # CN missing from the set's tables
            rows.append(p)
            A.append(a)
            B.append(b)
            c0.append(np.log10(sc * 1e9))                            # mb → pb; f(E*) is added in mu_points
            uu.append(scr.loc[p.reaction, "B_Bass"] + Q - Es)
            e = emu.error(p.reaction, st, p.xn, Es)
            if hf:
                e = np.hypot(e, hemu.error(p.reaction, st, p.xn, Es))
            ee.append(e)
        self.pts = pd.DataFrame(rows, columns=pts.columns).reset_index(drop=True)
        self.A = np.array(A).reshape(-1, NFEAT)
        self.B = np.array(B).reshape(-1, hemu.nf) if hf else None
        self.c0 = np.array(c0)
        self.u = np.array(uu, float)
        self.y = np.log10(self.pts.sigma_pb.values)
        self.emu_err = np.nan_to_num(np.array(ee, float), nan=0.3)
        self.s2 = self.pts.slog.values ** 2 + np.maximum(self.emu_err, S_EMU) ** 2
        self.xm = self.pts.x_m.values - 0.80
        self.rx = sorted(set(self.pts.reaction) | set(lim.reaction))
        self.zr = np.array([scr.loc[r, "Z_CN"] - Z0 for r in self.rx], float)
        self.nr = np.array([scr.loc[r, "N_CN"] - N0 for r in self.rx], float)
        self.ri = np.array([self.rx.index(r) for r in self.pts.reaction], dtype=int)
        self.limits = []          # (reaction index, A (nE, nx, NFEAT), B or None, c0 (nE, nx), log10 σ_lim, x_m, u)
        dqmap = (auth_dq(pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv"), scr)
                 if CFG.get("eplace", "v1") == "auth" else {})
        for _, l in lim.iterrows():
            Zp, Ap = nd.parse_nuclide(l.projectile)
            Zt, At = nd.parse_nuclide(l.target)
            Q = scr.loc[l.reaction, qc]
            e0, src = data_ecm(l.E_lab_MeV, l.Estar_mid, At / (At + Ap), scr.loc[l.reaction, "Q_med"],
                               row_dq(l, dqmap))
            if src is not None:                                       # same energy rule as the measured points
                Ecm = np.array([e0])
            else:
                Ecm = EGRID - Q                                       # unknown energy: maximum over E*
                Ecm = Ecm[(Ecm + Q >= 26) & (Ecm + Q <= 55)]
            xns = [int(l.channel[0])] if l.channel[0].isdigit() else [1, 2, 3, 4, 5]
            Es = Ecm + Q
            sc = interp_cap(cap, l.reaction, var, Ecm)
            ul = scr.loc[l.reaction, "B_Bass"] + Q - Es
            Al = np.stack([emu.rows(l.reaction, st, x, Es) for x in xns], axis=1)        # (nE, nx, NFEAT)
            cl = np.log10(np.clip(sc * 1e9, 1e-300, None))[:, None] * np.ones(len(xns))
            ok = np.isfinite(Al).all(axis=2) & np.isfinite(cl)
            Bl = None
            if hf:
                Bl = np.stack([hemu.rows(l.reaction, st, x, Es) for x in xns], axis=1)
                ok &= np.isfinite(Bl).all(axis=2)
                Bl = np.where(ok[..., None], Bl, 0.0)
            Al = np.where(ok[..., None], Al, 0.0)
            cl = np.where(ok, cl, -np.inf)                            # outside emulator / CCFULL grid: σ = 0
            self.limits.append((self.rx.index(l.reaction), Al, Bl, cl, np.log10(l.sigma_pb),
                                scr.loc[l.reaction, "x_m"] - 0.80, ul))
        self.has_meas = np.bincount(self.ri, minlength=len(self.rx)) > 0
        if CFG["pois"] > 0 and len(self.pts) and not self.fbd:
            ne = _event_counts(self.pts)
            ip = np.where(np.isfinite(ne) & (ne >= 1) & (ne <= CFG["pois"]))[0]
            if len(ip):
                self.ipois, self.npois = ip, ne[ip]
                self.se2_pois = np.maximum(self.emu_err[ip], S_EMU) ** 2      # + σ_pt² at evaluation
        if self.fbd:
            self._fbd_setup(cap, scr, var, st)

    # --------------------------------------------------------------------------------------- FBD P_CN
    def _fbd_setup(self, cap, scr, var, st):
        """One element per measured point and per energy of every limit: statics, E_cm, E*, σ_cap."""
        qc = qcol(st)
        rows, E, Es, sc, er = [], [], [], [], []
        for _, p in self.pts.iterrows():
            rows.append(fbd_static(p.reaction, st, scr))
            E.append(p.Ecm)
            Es.append(p.Ecm + scr.loc[p.reaction, qc])
            sc.append(interp_cap(cap, p.reaction, var, p.Ecm))
            er.append(self.rx.index(p.reaction))
        self.lim_slices = []
        for k, Al, Bl, cl, llim, xm, ul in self.limits:
            rx = self.rx[k]
            Q = scr.loc[rx, qc]
            Ecm = scr.loc[rx, "B_Bass"] - ul                             # ul = E*_B − E*  ⇒  E_cm = B_Bass − ul
            n0 = len(E)
            for e in Ecm:
                rows.append(fbd_static(rx, st, scr))
                E.append(e)
                Es.append(e + Q)
                sc.append(interp_cap(cap, rx, var, e))
                er.append(k)
            self.lim_slices.append(slice(n0, len(E)))
        self.fS = pcn_fbd.stack(rows) if rows else None
        self.fE, self.fEs = np.array(E, float), np.array(Es, float)
        self.fsc = np.nan_to_num(np.array(sc, float))
        self.fr = np.array(er, dtype=int)
        self.npts_f = len(self.pts)
        ref, Eref = FBD_PRIOR_REF
        self.f_ref = None
        if ref in scr.index:
            Ec = Eref - scr.loc[ref, qc]
            self.f_ref = (pcn_fbd.stack([fbd_static(ref, st, scr)]), np.array([Ec]), np.array([Eref]),
                          np.nan_to_num(np.atleast_1d(interp_cap(cap, ref, var, Ec))),
                          scr.loc[ref, "Z_CN"] - Z0, scr.loc[ref, "N_CN"] - N0)
        self._fbd_key, self._fbd_val = None, None

    def fbd_log10(self, v):
        """log10 ⟨P_fus⟩ for every FBD element (measured points first, then the limits' energies)."""
        key = v.tobytes()
        if key != self._fbd_key:
            dB = self.shift(v)[self.fr]
            p = pcn_fbd.pfus(self.fS, self.fE, self.fEs, self.fsc, v[3], v[4], dB)
            self._fbd_key, self._fbd_val = key, np.log10(np.clip(p, 1e-300, None))
        return self._fbd_val

    # --------------------------------------------------------------------------------------- model pieces
    def shift(self, v):
        """Barrier shift per reaction (MeV)."""
        dB = np.full(len(self.zr), v[0], float)
        if self.trend in BF_TRENDS:
            dB = dB + v[self.ig] * self.zr
        if self.trend == "bfZN":
            dB = dB + v[self.ih] * self.nr
        return dB

    def phis(self, v):
        """Emulator feature vectors per reaction: (Φ (n_rx, NFEAT), Ψ (n_rx, hemu.nf) or None); None if a barrier
        shift leaves the design box."""
        dB = self.shift(v)
        if np.any(dB < BOX["dB"][0]) or np.any(dB > BOX["dB"][1]):
            return None
        u = scale(np.column_stack([dB, np.full(len(dB), v[1]), np.full(len(dB), v[2])]))
        return features(u), (self.hemu.features(u, v[self.iI]) if evap_base(self.evap) == "HF" else None)

    def offset(self, v):
        """Z_CN term of log10 P0 per reaction."""
        return v[self.ig] * self.zr if self.trend == "pcnZ" else np.zeros(len(self.zr))

    def mu_points(self, v, P):
        """log10 σ (pb) at the measured points for δ = 0."""
        Phi, Psi = P
        off = self.offset(v)
        lw = np.einsum("ik,ik->i", self.A, Phi[self.ri])
        if Psi is not None:
            lw = lw + np.einsum("ik,ik->i", self.B, Psi[self.ri])
        if self.fbd:
            return self.c0 + lw + self.fbd_log10(v)[:self.npts_f] + off[self.ri]
        uf = self.u if self.ixb is None else self.u + v[self.ixb] * (self.xm + 0.80 - XB_REF) / 0.01
        return (self.c0 + log10_f(uf, v[ID]) + v[IE] * (-self.u - E_TILT) + lw + v[3] + v[4] * self.xm
                + off[self.ri])

    def limit_terms(self, v, P):
        """[(reaction index, log10(σ_model/σ_lim) at δ = 0)] for every upper limit."""
        Phi, Psi = P
        off = self.offset(v)
        out = []
        lf = self.fbd_log10(v) if self.fbd else None
        for j, (k, Al, Bl, cl, llim, xm, ul) in enumerate(self.limits):
            lw = Al @ Phi[k] + (Bl @ Psi[k] if Psi is not None else 0.0)
            if self.fbd:
                ls = cl + lf[self.lim_slices[j]][:, None] + lw + off[k]
            else:
                uf = ul if self.ixb is None else ul + v[self.ixb] * (xm + 0.80 - XB_REF) / 0.01
                ls = cl + (log10_f(uf, v[ID]) + v[IE] * (-ul - E_TILT))[:, None] + lw + v[3] + v[4] * xm + off[k]
            out.append((k, np.log10(np.sum(10.0 ** ls, axis=1).max() + 1e-300) - llim))
        return out

    # --------------------------------------------------------------------------------------- likelihood
    def loglike(self, v):
        tau, spt = v[5], v[6]
        P = self.phis(v)
        if P is None:
            return -1e300
        mu = self.mu_points(v, P)
        s2 = self.s2 + spt ** 2
        w = 1 / s2
        r = self.y - mu
        n = len(self.rx)
        sw = np.bincount(self.ri, w, n)
        swr = np.bincount(self.ri, w * r, n)
        swr2 = np.bincount(self.ri, w * r * r, n)
        slog = np.bincount(self.ri, np.log(2 * np.pi * s2), n)
        p = 1 / tau ** 2 + sw
        m = swr / p
        ll = -0.5 * (swr2 - p * m * m) - 0.5 * slog - 0.5 * np.log(tau ** 2 * p)
        ll = np.where(self.has_meas, ll, 0.0)
        if self.npois is not None:                  # Poisson points and limits on one adaptive GH grid of δ_r
            return self._loglike_pois(v, P, mu, s2, ll, m, p, tau)
        # upper limits: integrate δ_r over its conditional (measured points) or prior normal
        if self.limits:
            lam = {}
            for k, t in self.limit_terms(v, P):
                lam.setdefault(k, []).append(t)
            for k, lst in lam.items():
                sd = np.sqrt(1 / p[k]) if self.has_meas[k] else tau
                mk = m[k] if self.has_meas[k] else 0.0
                d = mk + np.sqrt(2) * sd * GH_X
                expo = sum(10.0 ** (t + d) for t in lst)
                ll[k] += np.log(np.sum(GH_W * np.exp(-expo)) + 1e-300)
        out = ll.sum()
        if self.pcn_prior and self.fbd:
            mu0, sd0 = PCN_PRIOR[:2]
            if self.f_ref is not None:
                S, Ec, Es, sc, zr, nr = self.f_ref
                dB = v[0] + (v[self.ig] * zr if self.trend in BF_TRENDS else 0.0) + \
                    (v[self.ih] * nr if self.trend == "bfZN" else 0.0)
                lp = np.log10(max(float(pcn_fbd.pfus(S, Ec, Es, sc, v[3], v[4], dB)[0]), 1e-300)) + \
                    (v[self.ig] * zr if self.trend == "pcnZ" else 0.0)
                out += -0.5 * ((lp - mu0) / sd0) ** 2
        elif self.pcn_prior:
            mu0, sd0, x0, z0 = PCN_PRIOR
            lp = v[3] + v[4] * (x0 - 0.80) + (v[self.ig] * (z0 - Z0) if self.trend == "pcnZ" else 0.0)
            out += -0.5 * ((lp - mu0) / sd0) ** 2
        return out if np.isfinite(out) else -1e300

    def _loglike_pois(self, v, P, mu, s2, ll, m, p, tau):
        """Rest of loglike for the Poisson option: ll holds the log-normal marginal of every reaction."""
        n = len(self.rx)
        sd = np.where(self.has_meas, np.sqrt(1 / p), tau)
        mk = np.where(self.has_meas, m, 0.0)
        S = np.zeros((n, len(GH_X)))
        use = np.zeros(n, bool)
        i, k = self.ipois, self.ri[self.ipois]
        d = mk[k][:, None] + np.sqrt(2) * sd[k][:, None] * GH_X                     # (n_p, K)
        se = np.sqrt(self.se2_pois + v[6] ** 2)
        lpo = pois_point_loglike(self.npois[:, None], self.y[i][:, None], mu[i][:, None] + d, se[:, None])
        lno = -0.5 * (self.y[i][:, None] - mu[i][:, None] - d) ** 2 / s2[i][:, None] - 0.5 * np.log(2 * np.pi * s2[i])[:, None]
        np.add.at(S, k, lpo - lno)
        use[k] = True
        if self.limits:
            dd = mk[:, None] + np.sqrt(2) * sd[:, None] * GH_X
            for kk, t in self.limit_terms(v, P):
                S[kk] -= 10.0 ** (t + dd[kk])
                use[kk] = True
        for kk in np.where(use)[0]:
            a = LOG_GH_W + S[kk]
            mx = a.max()
            ll[kk] += mx + np.log(np.sum(np.exp(a - mx)) + 1e-300)
        out = ll.sum()
        if self.pcn_prior:                          # α+β P0 prior (the Poisson option is not used with FBD)
            mu0, sd0, x0, z0 = PCN_PRIOR
            lp = v[3] + v[4] * (x0 - 0.80) + (v[self.ig] * (z0 - Z0) if self.trend == "pcnZ" else 0.0)
            out += -0.5 * ((lp - mu0) / sd0) ** 2
        return out if np.isfinite(out) else -1e300

    def loglike_delta(self, v, d):
        """log-likelihood of the data for a fixed random effect δ (scalar or one per reaction), no integration."""
        P = self.phis(v)
        if P is None:
            return -np.inf
        d = np.broadcast_to(np.asarray(d, float), (len(self.rx),))
        ll = 0.0
        if len(self.pts):
            mu = self.mu_points(v, P) + d[self.ri]
            s2 = self.s2 + v[6] ** 2
            t = -0.5 * (self.y - mu) ** 2 / s2 - 0.5 * np.log(2 * np.pi * s2)
            if self.npois is not None:
                i = self.ipois
                t[i] = pois_point_loglike(self.npois, self.y[i], mu[i], np.sqrt(self.se2_pois + v[6] ** 2))
            ll += np.sum(t)
        for k, t in self.limit_terms(v, P):
            ll -= 10.0 ** (t + d[k])
        return ll

    def prior_transform(self, u):
        return self.lo + (self.hi - self.lo) * np.asarray(u)


def run_nested(prob: Problem, nlive=400, seed=0):
    import dynesty
    from dynesty.utils import resample_equal
    rs = np.random.default_rng(seed)
    s = dynesty.NestedSampler(prob.loglike, prob.prior_transform, len(prob.names), nlive=nlive, rstate=rs,
                              sample="rwalk", bound="multi")
    s.run_nested(dlogz=0.1, print_progress=False)
    r = s.results
    w = np.exp(r.logwt - r.logz[-1])
    post = resample_equal(r.samples, w / w.sum(), rs)
    return float(r.logz[-1]), float(r.logzerr[-1]), post


# ----------------------------------------------------------------------------------------------- tasks
_G = {}


def _init(args):
    set_config(args.get("emu", "v2"), args.get("qsource", "kewpie"), args.get("hf_emu", "gp"), args.get("xb", False),
               args.get("poisson", 0), args.get("eplace", "v1"))
    if args.get("beta_max") is not None:
        PRIOR["beta"] = (PRIOR["beta"][0], args["beta_max"])
    _G["emu"] = Emulator()
    evaps = args.get("evaps", ["WE"])
    _G["hemu"] = HFEmulator() if needs_hf(evaps) else None
    _G["data"] = common_points(_G["emu"], load_data(args["prelim"]), verbose=args.get("verbose", False),
                               hemu=_G["hemu"], evaps=evaps)
    _G["args"] = args


def fit_task(job):
    trend, var, st, evap, excl = job
    a = _G["args"]
    cap, scr, pts, lim = _G["data"]
    prob = Problem(_G["emu"], cap, scr, pts, lim, var, st, a["pcn_prior"], exclude=excl, trend=trend, evap=evap,
                   hemu=_G["hemu"])
    logz, logzerr, post = run_nested(prob, nlive=a["nlive"],
                                     seed=zlib.crc32(f"{trend}|{var}|{st}|{excl}".encode()
                                                     + (b"" if evap == "WE" else evap.encode())))
    return dict(trend=trend, var=var, set=st, evap=evap, exclude=",".join(excl), logz=logz, logzerr=logzerr,
                post=post, npts=len(prob.pts), nlim=len(prob.limits))


def point_predictions(prob: Problem, post: np.ndarray, rng, nd_=400):
    """Posterior-predictive draws of log10 σ at the measured points of prob (δ_r from its conditional
    distribution given that reaction's data: in-sample check)."""
    idx = rng.choice(len(post), min(nd_, len(post)), replace=False)
    out = []
    for v in post[idx]:
        P = prob.phis(v)
        if P is None:
            continue
        mu = prob.mu_points(v, P)
        tau, spt = v[5], v[6]
        w = 1 / (prob.s2 + spt ** 2)
        n = len(prob.rx)
        p = 1 / tau ** 2 + np.bincount(prob.ri, w, n)
        m = np.bincount(prob.ri, w * (prob.y - mu), n) / p
        d = rng.normal(m, np.sqrt(1 / p))[prob.ri]
        out.append(mu + d)
    return np.array(out)


def loo_predict(emu, data, trend, var, st, rx, post, pcn_prior, rng, nd_=1000, evap="WE", hemu=None):
    """Predict the measured points of reaction rx from a posterior fitted WITHOUT rx: δ ~ N(0, τ²)."""
    cap, scr, pts, lim = data
    prob = Problem(emu, cap, scr, pts[pts.reaction == rx], lim.iloc[0:0], var, st, pcn_prior, trend=trend,
                   evap=evap, hemu=hemu)
    if len(prob.pts) == 0:
        return None
    idx = rng.choice(len(post), min(nd_, len(post)), replace=False)
    sims = []
    for v in post[idx]:
        P = prob.phis(v)
        if P is None:                                     # Z-extrapolated barrier shift outside the design box
            continue
        mu = prob.mu_points(v, P)
        sims.append(mu + rng.normal(0, v[5]) + rng.normal(0, np.sqrt(prob.s2 + v[6] ** 2)))   # incl. errors
    if len(sims) < 50:
        return None
    sims = np.array(sims)
    return prob.pts.assign(y=prob.y, pred_med=np.median(sims, 0), pred_16=np.percentile(sims, 16, 0),
                           pred_84=np.percentile(sims, 84, 0), pred_2p5=np.percentile(sims, 2.5, 0),
                           pred_97p5=np.percentile(sims, 97.5, 0), pit=(sims < prob.y[None, :]).mean(0),
                           frac_valid=len(sims) / len(idx))


def quant_str(post, names):
    q = np.percentile(post, [16, 50, 84], axis=0)
    return {k: f"{q[1, i]:.3g} [{q[0, i]:.3g}, {q[2, i]:.3g}]" for i, k in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcn-prior", action="store_true")
    ap.add_argument("--prelim", action="store_true", help="include preliminary upper limits")
    ap.add_argument("--loo", action="store_true", help="leave-one-reaction-out refits")
    ap.add_argument("--trends", default="pcnZ,bfZ,bfZN")
    ap.add_argument("--evap", default="WE", help="evaporation (and P_CN) models, e.g. WE,HF or WE,HF,WE+FBD,HF+FBD")
    ap.add_argument("--hf-emu", default="gp", choices=["gp", "quad"], help="emulator of the HF correction D")
    ap.add_argument("--emu", default="v2", choices=list(BOXES))
    ap.add_argument("--qsource", default="kewpie", choices=["kewpie", "screen"])
    ap.add_argument("--beta-max", type=float, default=None,
                    help="upper bound of β (e.g. 0: P_CN may not rise with x_m); output tag gets _bneg")
    ap.add_argument("--name", default="", help="output directory name (default from the options)")
    ap.add_argument("--nlive", type=int, default=400)
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--xb", action="store_true",
                    help="fissility-dependent shift of the fusion barrier (parameter xb; sensitivity variants)")
    ap.add_argument("--poisson", type=int, default=0,
                    help="Poisson likelihood for points with at most N events (0 = off; sensitivity variants)")
    ap.add_argument("--eplace", default="v1", choices=["v1", "auth"],
                    help="energy placement of the data: v1 (production) or auth (E* path with the authors' Q; "
                         "combine_xs.auth_dq; sensitivity variants)")
    ap.add_argument("--save-loo-post", action="store_true",
                    help="also save the posteriors of the leave-one-out fits (loo_post/; shesim.loo_reaction)")
    args = ap.parse_args()
    tag = args.name or (("pcnprior" if args.pcn_prior else "flat") + ("_prelim" if args.prelim else "")
                        + ("_bneg" if args.beta_max is not None else ""))
    out = CAL / tag
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("posterior_*.npy"):
        f.unlink()
    evaps = args.evap.split(",")
    A = dict(pcn_prior=args.pcn_prior, prelim=args.prelim, nlive=args.nlive, beta_max=args.beta_max, emu=args.emu,
             qsource=args.qsource, evaps=evaps, hf_emu=args.hf_emu)
    if args.xb:                                      # key only when set, so that settings.json of other runs is unchanged
        A.update(xb=True, xb_prior=PRIOR_XB, xb_ref=XB_REF)
    if args.poisson:
        A.update(poisson=args.poisson)
    if args.eplace != "v1":
        A.update(eplace=args.eplace)
    _init(dict(A, verbose=True))
    emu, hemu, data = _G["emu"], _G["hemu"], _G["data"]
    cap, scr, pts, lim = data
    print(f"data: {len(pts)} measured points in {pts.reaction.nunique()} reactions, {len(lim)} upper limits")
    emu.cv.to_csv(out / "emulator_cv.csv", index=False, float_format="%.4g")
    rel = emu.cv[emu.cv.lw_ref > -12]
    print(f"WE emulator ({args.emu}) LOO-CV (log10 W > −12): median rms {rel.rms_loo.median():.3f} dex, 95th pct "
          f"{rel.rms_loo.quantile(0.95):.3f}, max {rel.max_loo.max():.3f}")
    if hemu is not None and hemu.cv.empty:
        raise SystemExit(f"HF correction D could not be fitted: {hemu.ndesign} HF design points found, each fit needs "
                         f"at least {hemu.min_pts} finished points (HF and WE) per column")
    if len(pts) == 0:
        raise SystemExit("no measured point is usable in every model (see 'points dropped' above)")
    if hemu is not None:
        hemu.cv.to_csv(out / "emulator_hf_cv.csv", index=False, float_format="%.4g")
        print(f"HF correction D ({hemu.ndesign} design points; {hemu.describe()}) LOO-CV: median rms "
              f"{hemu.cv.rms_loo.median():.3f} dex, 95th pct {hemu.cv.rms_loo.quantile(0.95):.3f}")
    trends = args.trends.split(",")
    models = model_list(trends, evaps, hemu)
    jobs = [m + ((),) for m in models]
    loo_rx = sorted(pts.reaction.unique()) if args.loo else []
    jobs += [m + ((r,),) for r in loo_rx for m in models]
    with Pool(args.j, initializer=_init, initargs=(A,)) as pool:
        res = pool.map(fit_task, jobs, chunksize=1)
    full = [r for r in res if not r["exclude"]]
    ev = pd.DataFrame([{k: v for k, v in r.items() if k not in ("post", "exclude")} for r in full])
    ev["weight"] = np.exp(ev.logz - ev.logz.max())
    ev["weight"] /= ev.weight.sum()
    ev["weight_in_trend"] = ev.groupby("trend").logz.transform(lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum())
    qs = []
    for r in full:
        np.save(out / f"posterior_{model_tag(r['trend'], r['var'], r['set'], r['evap'])}.npy", r["post"])
        qs.append(quant_str(r["post"], pnames(r["trend"], r["evap"])))
    ev = pd.concat([ev, pd.DataFrame(qs)], axis=1)
    ev.to_csv(out / "evidence.csv", index=False)
    pd.set_option("display.width", 300)
    print(ev.round(4).to_string(index=False))
    lse = lambda z: np.log(np.exp(z - z.max()).sum()) + z.max()            # noqa: E731
    print("\nlog evidence summed over combinations, by trend / evaporation model / set:")
    for col in ("trend", "evap", "set"):
        print(ev.groupby(col).logz.apply(lse).round(2).to_string(), "\n")

    rng = np.random.default_rng(5)
    fp = []
    for r in full:
        prob = Problem(emu, cap, scr, pts, lim, r["var"], r["set"], args.pcn_prior, trend=r["trend"], evap=r["evap"],
                       hemu=hemu)
        sims = point_predictions(prob, r["post"], rng)
        fp.append(prob.pts.assign(trend=r["trend"], var=r["var"], set=r["set"], evap=r["evap"], y=prob.y,
                                  fit_med=np.median(sims, 0), fit_16=np.percentile(sims, 16, 0),
                                  fit_84=np.percentile(sims, 84, 0)))
    fp = pd.concat(fp, ignore_index=True)
    fp.to_csv(out / "fit_points.csv", index=False, float_format="%.4g")

    if args.loo and args.save_loo_post:
        (out / "loo_post").mkdir(exist_ok=True)
        for r in res:
            if r["exclude"]:
                np.save(out / "loo_post" / f"posterior_{model_tag(r['trend'], r['var'], r['set'], r['evap'])}"
                                           f"__LOO_{r['exclude']}.npy", r["post"])
    if args.loo:
        lo = []
        for r in res:
            if not r["exclude"]:
                continue
            p = loo_predict(emu, data, r["trend"], r["var"], r["set"], r["exclude"], r["post"], args.pcn_prior,
                            rng, evap=r["evap"], hemu=hemu)
            if p is not None:
                lo.append(p.assign(trend=r["trend"], var=r["var"], set=r["set"], evap=r["evap"], left_out=r["exclude"],
                                   logz_loo=r["logz"]))
        lo = pd.concat(lo, ignore_index=True)
        lo.to_csv(out / "loo.csv", index=False, float_format="%.4g")
        # summary: per model, fraction of left-out points inside the 68/95 % predictive interval, rms error
        lo["in68"] = (lo.y >= lo.pred_16) & (lo.y <= lo.pred_84)
        lo["in95"] = (lo.y >= lo.pred_2p5) & (lo.y <= lo.pred_97p5)
        lo["in_x3"] = np.abs(lo.y - lo.pred_med) < np.log10(3)
        s = lo.groupby(["trend", "var", "set", "evap"]).agg(
            n=("y", "size"), cover68=("in68", "mean"), cover95=("in95", "mean"), within_x3=("in_x3", "mean"),
            rms_dex=("y", lambda y: np.sqrt(np.mean((y - lo.loc[y.index, "pred_med"]) ** 2))))
        s.to_csv(out / "loo_summary.csv", float_format="%.3f")
        print(s.round(3).to_string())
    (out / "settings.json").write_text(json.dumps(dict(A, trends=trends, prior=PRIOR, trend_priors=TRENDS,
                                                       z_ref=Z0, n_ref=N0, pcn_prior_def=PCN_PRIOR, s_emu=S_EMU,
                                                       design=BOX, hf_design=HF_DESIGN,
                                                       hf_gp=(dict(ell=list(hemu.ell), eta=hemu.eta)
                                                              if hemu is not None and hemu.kind == "gp" else None)),
                                                  indent=1))
    print("→", out)


if __name__ == "__main__":
    main()
