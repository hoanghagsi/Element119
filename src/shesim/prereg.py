"""Pre-registered prediction for ⁵⁰Ti+²⁴⁹Bk: tables, figure and machine-readable files for the manuscript in
paper/prereg_50Ti249Bk. main.tex inputs the generated files, so the text follows the calibration.

In:  results/calib/<variant>/{predictions.csv, predictions_thin.csv, sheet_summary.csv, sheet_chains.csv,
     evidence.csv, loo.csv, settings.json, posterior_*.npy}
Out: paper/prereg_50Ti249Bk/{values.tex, tab_optimum.tex, tab_thin.tex, tab_chain.tex, fig_prediction.pdf/.png,
     prediction_50Ti249Bk_target.csv, prediction_50Ti249Bk_thin.csv, SHA256SUMS}
The FBD structural alternative enters only as text values and a line in the figure, through the *_alt
columns of sheet_summary.csv (shesim.prediction_sheet) and results/calib/fbd_loo/loo_bma_by_evap.csv.
Test rule, Q-value propagation, ⁵⁰Ti bias, RIKEN limit, ²⁴⁹Cf in-growth and per-channel accuracy enter as text
values from results/calib/<variant>/prereg_checks{.json,_counts.csv,_q.csv} (shesim.prereg_checks).
Run: python -m shesim.prereg [--variant pcnprior_v2]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import datetime as dt
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import nuclear_data as nd  # noqa: E402
from .calibrate import CAL, model_tag, pnames  # noqa: E402
from .predict import EFF, PMUA  # noqa: E402
from .target_eloss import AN_LAYER_MGCM2  # noqa: E402

RX = "50Ti+249Bk"
OUT = nd.ROOT / "paper" / "prereg_50Ti249Bk"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
CH_COL = {"2": "#f2a600", "3": "#257de0", "4": "#f47230", "5": "#00b894"}
TASCA = (281.5, 65.0)               # E_lab mid-target (MeV), σ limit (fb) for the sum of channels, PRC 102 064602
# Efficiency for the days-per-event column of Table I: midpoint of the DGFRS-2 range for ⁵⁰Ti (0.30-0.40,
# data/experiment/facilities.csv, back-calculated from ²⁴²Pu+⁵⁰Ti), replacing the generic 0.6 of predict.EFF.
EFF_TAB = 0.35
BK249_T12_D = 327.2                 # ²⁴⁹Bk half-life (d), NUBASE2020 (data/ame2020/nubase_4.mas20.txt)
JINR_DOSE = 1e19                    # dose quoted by JINR (June 2026) for a one-event sensitivity of 180-200 fb
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
ROMAN = {"2": "Two", "3": "Three", "4": "Four", "5": "Five"}


def mixture_quantiles(meds, sds, w, qs):
    from scipy.stats import norm
    x = np.linspace(np.min(meds - 6 * sds), np.max(meds + 6 * sds), 4000)
    cdf = sum(wi * norm.cdf(x, m, s) for m, s, wi in zip(meds, sds, w)) / np.sum(w)
    return np.interp(qs, cdf, x)


def loo_bma(out, ev):
    """Leave-one-reaction-out accuracy of the model average: every point's prediction is the evidence-weighted
    mixture of the per-model predictive distributions (normal approximation from their 16/84 % quantiles)."""
    lo = pd.read_csv(out / "loo.csv")
    if "evap" not in lo:
        lo["evap"] = "WE"
    w = ev.set_index(["trend", "var", "set", "evap"]).weight
    lo["w"] = [w.get(k, 0.0) for k in zip(lo.trend, lo["var"], lo.set, lo.evap)]
    rows = []
    for key, g in lo.groupby(["left_out", "xn", "Ecm", "sigma_pb"]):
        g = g[g.w > 0]
        if g.empty:
            continue
        sd = np.clip((g.pred_84 - g.pred_16).values / 2, 1e-3, None)
        q = mixture_quantiles(g.pred_med.values, sd, g.w.values, [0.025, 0.5, 0.975])
        y = g.y.iloc[0]
        rows.append(dict(reaction=key[0], y=y, med=q[1], lo=q[0], hi=q[2]))
    r = pd.DataFrame(rows)
    res = r.y - r.med
    return dict(n=len(r), nrx=r.reaction.nunique(), rms=np.sqrt(np.mean(res ** 2)),
                x3=np.mean(np.abs(res) < np.log10(3)), in95=np.mean((r.y >= r.lo) & (r.y <= r.hi)))


def fmt_sig(x):
    if x < 0.01:
        return r"$<$0.01"
    return f"{x:.2g}" if x < 10 else f"{x:.0f}"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fig(pr, th, path_stem, tha=None):
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=170)
    for ax in axs:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(TXT2)
        ax.tick_params(colors=TXT2, labelsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 3e3)
    # (a) target-averaged, entrance energy
    ax = axs[0]
    a = pr[pr.models == "all"]
    for x, col in CH_COL.items():
        d = a[a.xn == x].sort_values("E_entry")
        ax.fill_between(d.E_entry, d.p16, d.p84, color=col, alpha=0.18, lw=0)
        ax.plot(d.E_entry, d.med, color=col, lw=2, label=f"{x}n")
        if x in ("3", "4"):
            for c in ("p2p5", "p97p5"):
                ax.plot(d.E_entry, d[c], color=col, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(a.E_entry.min() + 2, a.E_entry.max() - 4)
    ax.set_xlabel("beam energy at the target entrance (MeV)", color=TXT, fontsize=10)
    ax.set_ylabel("σ_ER (fb)", color=TXT, fontsize=10)
    ax.set_title("(a) averaged over the target: 0.5 mg/cm² ²⁴⁹Bk on 0.68 mg/cm² Ti\n"
                 "     median, 68 % (band) and 95 % (dashed, 3n and 4n)", loc="left", fontsize=10, color=TXT)
    ax.legend(fontsize=9, frameon=False, loc="upper left", labelcolor=TXT, ncol=4)
    # (b) thin target, mid-target energy, sub-mixtures
    ax = axs[1]
    t = th[th.models == "all"]
    for x, col in CH_COL.items():
        d = t[t.xn == x].sort_values("E_lab_mid")
        ax.fill_between(d.E_lab_mid, d.p16, d.p84, color=col, alpha=0.18, lw=0)
        ax.plot(d.E_lab_mid, d.med, color=col, lw=2)
    subs = [m for m in ("WE", "HF") if m in set(th.models)]
    for m, ls in zip(subs, ((0, (5, 2)), (0, (1, 1.4)))):
        for x in ("3", "4"):
            d = th[(th.models == m) & (th.xn == x)].sort_values("E_lab_mid")
            ax.plot(d.E_lab_mid, d.med, color=CH_COL[x], lw=1.2, ls=ls)
        w = th[th.models == m].weight.iloc[0]
        ax.plot([], [], color=TXT2, lw=1.2, ls=ls, label=f"{m} models only (posterior weight {w:.2f})")
    if tha is not None:                                   # structural alternative, not in the average
        for x in ("3", "4"):
            d = tha[(tha.models == "all") & (tha.xn == x)].sort_values("E_lab_mid")
            ax.plot(d.E_lab_mid, d.med, color=CH_COL[x], lw=1.2, ls=(0, (6, 2, 1, 2)))
        ax.plot([], [], color=TXT2, lw=1.2, ls=(0, (6, 2, 1, 2)), label="FBD form of P_CN (not in the average)")
    d = t[t.xn == "sum"].sort_values("E_lab_mid")
    ax.plot(d.E_lab_mid, d.med, color=TXT2, lw=1, ls=(0, (1, 2)), label="sum 2n–5n, median")
    ax.plot(*TASCA, marker="v", ms=9, mfc="white", mec=TXT, mew=1.5, ls="none", label="TASCA 2020 limit (sum)")
    ax.set_xlim(t.E_lab_mid.min() + 2, t.E_lab_mid.max() - 4)
    ax.set_xlabel("beam energy at mid-target (MeV), thin target", color=TXT, fontsize=10)
    f = lambda e, d=d: np.interp(e, d.E_lab_mid, d.Estar_mid)            # noqa: E731
    g = lambda e, d=d: np.interp(e, d.Estar_mid, d.E_lab_mid)            # noqa: E731
    top = ax.secondary_xaxis("top", functions=(f, g))
    top.tick_params(colors=TXT2, labelsize=8)
    top.set_xlabel("E* (MeV), Q = median over mass tables", color=TXT2, fontsize=8.5)
    ax.set_title("(b) thin-target excitation function (σ at one energy)", loc="left", fontsize=10, color=TXT)
    ax.legend(fontsize=8, frameon=False, loc="upper right", labelcolor=TXT)
    fig.tight_layout()
    fig.savefig(path_stem.with_suffix(".png"))
    fig.savefig(path_stem.with_suffix(".pdf"))
    plt.close(fig)


def tex_jpi(s):
    """'1/2-' -> '1/2^-'; alternatives '1-/6-' -> '1^-/6^-'; K = 0 doublet '0/1-' -> '0^-/1^-'."""
    import re
    if re.fullmatch(r"0/1[+-]", s):
        return f"0^{s[-1]}/1^{s[-1]}"
    return "/".join(f"{p_[:-1]}^{p_[-1]}" for p_ in re.split(r"(?<=[+-])/", s) if p_)


def spin_values():
    """Macros from shesim.spin_ws (results/spin): validation accuracy and J^π of the chain heads."""
    d = nd.ROOT / "results" / "spin"
    V = {}
    if not (d / "validation_summary.csv").exists():
        return V
    vs = pd.read_csv(d / "validation_summary.csv").set_index(["cls", "source"])
    pc = lambda c, s_: f"{100 * vs.loc[(c, s_), 'frac_match']:.0f}"          # noqa: E731
    V.update(SpinN=f"{vs.loc[('odd-A', 'WS+FRDM2012'), 'n']}", SpinOON=f"{vs.loc[('odd-odd', 'WS+FRDM2012'), 'n']}",
             SpinFrdm=pc("odd-A", "WS+FRDM2012"), SpinWsFour=pc("odd-A", "WS+WS4"),
             SpinBskg=pc("odd-A", "BSkG3 table"), SpinHfb=pc("odd-A", "HFB-31 table"),
             SpinOOFrdm=pc("odd-odd", "WS+FRDM2012"), SpinOOWsFour=pc("odd-odd", "WS+WS4"),
             SpinOOBskg=pc("odd-odd", "BSkG3 table"))
    ch = pd.read_csv(d / "chain_spins.csv")
    def cand(col):                    # all J^π candidates, ordered by J: "0^-, 1^- or 6^-"
        import re
        from fractions import Fraction
        parts = set()
        for j in col:
            if re.fullmatch(r"0/1[+-]", j):
                parts |= {"0" + j[-1], "1" + j[-1]}
            else:
                parts |= {x for x in re.split(r"(?<=[+-])/", j) if x}
        tex = [f"{x[:-1]}^{x[-1]}" for x in sorted(parts, key=lambda x: Fraction(x[:-1]))]
        return tex[0] if len(tex) == 1 else ", ".join(tex[:-1]) + r"\text{ or }" + tex[-1]

    for A, tag in ((295, "UueA"), (296, "UueB")):
        g = ch[(ch.Z == 119) & (ch.A == A)]
        V[f"Spin{tag}"] = cand(g.jpi)
        V[f"Spin{tag}sph"] = cand(g.jpi_beta0)
        V[f"Spin{tag}Btwo"] = f"{g.b2.abs().max():.2f}"
    V.update(spin_fit_values(d))
    return V


# literature inputs of the physics checks (data placement, E* scales, barrier distributions, other predictions)
TASCA_ESTAR_MS96 = 43.2              # E* of ²⁹⁹119 at TASCA[0] with the MS96 CN mass, PRC 102 064602
B0_EXP = {"48Ca+248Cm": 199.5,       # average QE barrier (MeV, c.m.): T. Tanaka PRL 124 052502 (as in JPSJ 91 084201)
          "50Ti+248Cm": 220.3,       # Gall et al., JPSJ 94 094201 (2025)
          "51V+248Cm": 225.6}        # M. Tanaka et al., JPSJ 91 084201 (2022)
BSIDE_RATIO = 233.0 / 225.6          # B_side / B0 of ⁵¹V+²⁴⁸Cm (JPSJ 91 084201); E_opt in [B_side, 1.015 B_side]
ECC3 = (229.0, "4", 13.2)            # E_cm (MeV), channel, σ (fb) of the ECC3 maximum, arXiv:2610.24444
DNS = (267.5, "3", 27.0)             # E_lab (MeV), channel, σ (fb) of the DNS maximum, arXiv:2611.13953


def physics_values(out, variant, th):
    """Macros of the physics review: data placed with the authors' Q (variants <variant>_eauth, _xb_eauth), E* scales,
    beam-level pooling (prereg_checks beampool), barrier distributions, other 2026 predictions at the same energy."""
    from . import combine_xs as cx
    V = {}
    g2 = lambda x: f"{x:.2g}"                                                   # noqa: E731
    scr = cx.add_model_q(pd.read_csv(nd.ROOT / "results" / "screen" / "reaction_screen.csv").set_index("reaction"))
    xs = pd.read_csv(nd.ROOT / "data" / "exp_xs" / "she_xs.csv")
    try:
        rxs = sorted(set(pd.read_csv(out / "fit_points.csv").reaction))
        saved = cx.EPLACE["mode"]
        try:
            cx.EPLACE["mode"] = "v1"
            a = cx.measured_points(xs, scr, rxs)
            cx.EPLACE["mode"] = "auth"
            b = cx.measured_points(xs, scr, rxs)
        finally:
            cx.EPLACE["mode"] = saved
        d = a.Ecm.values - b.Ecm.values
        m = np.abs(d) > 1e-6
        dq = cx.auth_dq(xs, scr)
        ti = b[(b.reaction == "50Ti+242Pu")]
        V.update(EplN=str(int(m.sum())), EplNtot=str(len(a)), EplShiftMin=f"{d[m].min():.1f}",
                 EplShiftMax=f"{d[m].max():.1f}", EplShiftTi=f"{d[(a.reaction == '50Ti+242Pu').values].max():.1f}",
                 EplDqMin=f"{min(dq.values()):.1f}", EplDqMax=f"{max(dq.values()):.1f}",
                 EplTiEcmHi=f"{ti.Ecm.max():.1f}", EplTiEcmLo=f"{ti.Ecm.min():.1f}",
                 EstarTiPuTwo=f"{ti.Ecm.max() + scr.loc['50Ti+242Pu', 'Q_med']:.1f}",
                 EstarTiPuFour=f"{b[b.reaction == '50Ti+244Pu'].Ecm.max() + scr.loc['50Ti+244Pu', 'Q_med']:.1f}")
        # E* scales: MS96 (DGFRS, TASCA) − Q_med for ²⁹⁹119 (TASCA) and ²⁹²Lv (⁵⁴Cr+²³⁸U row, same CN as ⁵⁰Ti+²⁴²Pu)
        e_cm = TASCA[0] * 249 / 299
        V["MsOffsetBk"] = f"{TASCA_ESTAR_MS96 - (e_cm + scr.loc[RX, 'Q_med']):.1f}"
        V["MsTascaQmed"] = f"{e_cm + scr.loc[RX, 'Q_med']:.1f}"
        V["MsOffsetLv"] = f"{dq[(116, 292)]:.1f}"
        # barrier distributions vs Bass
        bb = {r: scr.loc[r, "B_Bass"] - b0 for r, b0 in B0_EXP.items()}
        V.update(BassBzeroCa=f"{bb['48Ca+248Cm']:.1f}", BassBzeroTi=f"{bb['50Ti+248Cm']:.1f}",
                 BassBzeroV=f"{bb['51V+248Cm']:.1f}", BzeroCa=f"{B0_EXP['48Ca+248Cm']:g}",
                 BzeroTi=f"{B0_EXP['50Ti+248Cm']:g}", BzeroV=f"{B0_EXP['51V+248Cm']:g}",
                 BsideRatio=f"{100 * (BSIDE_RATIO - 1):.1f}")
        bside = lambda r: BSIDE_RATIO * (scr.loc[r, "B_Bass"] - bb["50Ti+248Cm"])           # noqa: E731
        bs_bk = bside(RX)
        V.update(BsideEstarLo=f"{bs_bk + scr.loc[RX, 'Q_med']:.0f}",
                 BsideEstarHi=f"{1.015 * bs_bk + scr.loc[RX, 'Q_med']:.0f}")
        bs_pu = bside("50Ti+242Pu")
        V.update(TiPuBelowBside=f"{bs_pu - ti.Ecm.max():.1f}", TiPuLowBelowBside=f"{bs_pu - ti.Ecm.min():.1f}",
                 TiPuLowAboveBzero=f"{ti.Ecm.min() - (scr.loc['50Ti+242Pu', 'B_Bass'] - bb['50Ti+248Cm']):.1f}")
    except FileNotFoundError:
        pass
    # variants with the data placed with the authors' Q
    for v, pre in ((f"{variant}_eauth", "Epl"), (f"{variant}_xb_eauth", "EplXb")):
        try:
            t = pd.read_csv(CAL / v / "ti242_shape_test.csv").set_index(["evap", "channel"])
            V[f"{pre}TiShapeP"] = f"{t.loc[('WE', 'sum xn'), 'p_value']:.3f}"
            V[f"{pre}TiShapePthree"] = f"{t.loc[('WE', '3n'), 'p_value']:.2f}"
            p_ = pd.read_csv(CAL / v / "predictions.csv", dtype={"xn": str})
            p_ = p_[(p_.reaction == RX) & (p_.models == "all") & (p_.xn == "3")]
            j = (p_.Estar_mid - 41).abs().idxmin()
            V.update({f"{pre}SigFortyOne": fmt_sig(p_.loc[j, "med"]), f"{pre}SigFortyOneLo": fmt_sig(p_.loc[j, "p16"]),
                      f"{pre}SigFortyOneHi": fmt_sig(p_.loc[j, "p84"])})
        except (FileNotFoundError, KeyError):
            pass
    try:
        v = CAL / f"{variant}_eauth"
        R = pd.read_csv(v / "prereg_checks_counts.csv")
        r = R[(R.days == 100) & ~R.bk_decay].iloc[0]
        c = json.loads((v / "prereg_checks.json").read_text())
        V.update(EplNhi=str(int(r.n_reject_high)), EplPgeNhi=f"{r.P_ge_nhi:.3f}", EplPone=f"{r.P_ge1:.2f}",
                 EplTiBiasA=f"{c['ti_bias']['factor'][0]:.1f}", EplTiBiasB=f"{c['ti_bias']['factor'][1]:.1f}")
    except (FileNotFoundError, KeyError, IndexError):
        pass
    # beam-level pooling of the random effects (production posterior)
    try:
        bp = pd.DataFrame(json.loads((out / "prereg_beampool.json").read_text())["rows"]).set_index("f")
        lo, hi = bp.loc[0.25], bp.loc[0.75]
        V.update(BeamBtiLo=f"{lo.b_ti_mean:.2f}", BeamBtiHi=f"{hi.b_ti_mean:.2f}",
                 BeamSigBase=g2(bp.loc[0.0, "sigma_p50"]), BeamSigLo=g2(lo.sigma_p50), BeamSigHi=g2(hi.sigma_p50),
                 BeamPoneBase=f"{bp.loc[0.0, 'P_ge1_100d']:.2f}", BeamPoneLo=f"{lo.P_ge1_100d:.2f}",
                 BeamPoneHi=f"{hi.P_ge1_100d:.2f}",
                 BeamNhi=str(int(bp.n_reject_high_100d.iloc[1:].min())) if bp.n_reject_high_100d.iloc[1:].nunique() == 1
                 else f"{int(bp.n_reject_high_100d.iloc[1:].min())}--{int(bp.n_reject_high_100d.iloc[1:].max())}")
    except (FileNotFoundError, KeyError):
        pass
    # other 2026 predictions at the same beam energy (thin target, model average)
    s = th[th.models == "all"]
    e_ecc = ECC3[0] * 299 / 249
    for lab, E, xn in (("Ecc", e_ecc, ECC3[1]), ("EccSum", e_ecc, "sum"), ("Dns", DNS[0], DNS[1])):
        q = s[s.xn == xn]
        k = (q.E_lab_mid - E).abs().idxmin()
        V.update({lab: fmt_sig(q.loc[k, "med"]), f"{lab}Lo": fmt_sig(q.loc[k, "p16"]), f"{lab}Hi": fmt_sig(q.loc[k, "p84"]),
                  f"{lab}Top": fmt_sig(q.loc[k, "p97p5"])})
    V.update(EccElab=f"{e_ecc:.0f}", EccEcm=f"{ECC3[0]:g}", EccSig=f"{ECC3[2]:g}", DnsElab=f"{DNS[0]:g}",
             DnsSig=f"{DNS[2]:g}")
    return V


def check_values(out):
    """Macros from shesim.prereg_checks: count-based test, Q of ²⁹⁹119, ⁵⁰Ti bias, RIKEN limit, ²⁴⁹Cf in-growth."""
    f = out / "prereg_checks.json"
    if not f.exists():
        return {}
    c = json.loads(f.read_text())
    R = pd.read_csv(out / "prereg_checks_counts.csv")
    Q = pd.read_csv(out / "prereg_checks_q.csv")
    g2 = lambda x: f"{x:.2g}"                                                   # noqa: E731
    r100 = R[(R.days == 100) & ~R.bk_decay].iloc[0]
    r100d = R[(R.days == 100) & R.bk_decay].iloc[0]
    rinf = R[R.bk_decay].sort_values("days").iloc[-1]
    t = c["testability"]
    V = dict(TestFbPerEvent=f"{r100.fb_per_event:.0f}", TestNhi=f"{int(r100.n_reject_high)}",
             TestSigHi=f"{r100.sigma_reject_high:.0f}", TestDaysNull=f"{round(t['days_null_rejects'], -2):.0f}",
             TestYearsNull=f"{t['days_null_rejects'] / 365.25:.1f}", TestPzeroDecay=f"{rinf.P0:.2f}",
             TestPoneDecay=f"{r100d.P_ge1:.2f}", TestPone=f"{r100.P_ge1:.2f}",
             TestPgeNhi=f"{r100.P_ge_nhi:.3f}", TestPgeNhiM=f"{r100.P_ge_nhi_minus1:.3f}",
             TestNhiM=f"{int(r100.n_reject_high) - 1}")
    q3 = Q[Q.xn == "3"].set_index("q_unc")
    V.update(QsigRel=f"{c['q']['sigma_Q_rel']:.2f}", QsigAbs=f"{c['q']['sigma_Q_abs']:.1f}",
             QmedMinusWsFour=f"{c['q']['Q_med'] - c['q']['Q_by_set']['WS4+BFWS4']:.1f}")
    for lab, tag in (("none", "Nom"), ("relative", "Rel"), ("absolute", "Abs")):
        for k, suf in (("p50", ""), ("p16", "Lo"), ("p84", "Hi")):
            V[f"QThree{tag}{suf}"] = g2(q3.loc[lab, k])
    b = c["ti_bias"]
    V.update(TiBiasA=f"{b['factor'][0]:.1f}", TiBiasB=f"{b['factor'][1]:.1f}", TiZA=f"{b['z'][0]:+.2f}",
             TiZB=f"{b['z'][1]:+.2f}", TiZ=f"{b['z_combined']:.2f}", TiZp=f"{b['p_one_sided']:.2f}")
    l2 = c["loo_channel"]["2"]
    V.update(TwoNn=f"{l2['n']}", TwoNfactor=f"{l2['factor']:.1f}")
    rk = c["riken"]
    V.update(RikenP=f"{rk['p_above_at_max']:.2f}", RikenSigBefore=g2(rk["production"]["sigma3n_thin_E41"][1]),
             RikenSigAfter=g2(rk["with_riken_limit"]["sigma3n_thin_E41"][1]),
             RikenPoneBefore=f"{rk['production']['P1_100d']:.2f}",
             RikenPoneAfter=f"{rk['with_riken_limit']['P1_100d']:.2f}")
    ev = pd.read_csv(out / "evidence.csv")
    V["WsFourWeight"] = f"{ev[ev.set == 'WS4+BFWS4'].weight.sum() / ev.weight.sum():.2f}"
    cf = c["cf"]
    sc = next(x for x in cf["scenarios"] if x["days_since_separation_at_start"] == 31 and x["beam_days"] == 195)
    V.update(CfAge=f"{sc['days_since_separation_at_start']}", CfDays=f"{sc['beam_days']}",
             CfBk=f"{100 * sc['bk_frac_mean']:.0f}", CfFrac=f"{100 * sc['frac120_of_events']:.0f}",
             CfPone=f"{sc['P_ge1_120']:.2f}", CfEstar=f"{cf['Estar_Cf']:.0f}")
    return V


def spin_fit_values(d):
    """Macros from shesim.spin_fit --summary (results/spin/fit_summary.json): out-of-sample accuracy of the refitted
    proton potential and the J^π probabilities of the chain heads in the chosen model."""
    import re
    f = d / "fit_summary.json"
    if not f.exists():
        return {}
    s = json.loads(f.read_text())
    pc = lambda x: f"{100 * x:.0f}"                                          # noqa: E731
    un, ch = s["scores"]["universal"], s["scores"]["chosen"]
    P = s["params"]
    V = dict(SpinUnivCv=pc(un["cv"]["all"]["top1"]), SpinFitCv=pc(ch["cv"]["all"]["top1"]),
             SpinNp=f"{ch['cv']['p']['n']}", SpinUnivCvP=pc(un["cv"]["p"]["top1"]),
             SpinFitCvP=pc(ch["cv"]["p"]["top1"]),
             SpinNexP=f"{ch['extrapolation']['p']['n']}", SpinUnivExP=pc(un["extrapolation"]["p"]["top1"]),
             SpinFitExP=pc(ch["extrapolation"]["p"]["top1"]), SpinUnivCvN=pc(un["cv"]["n"]["top1"]),
             SpinFitCvN=pc(ch["cv"]["n"]["top1"]),
             SpinOOUniv=pc(s["oddodd"]["universal"]["top1"]), SpinOOFit=pc(s["oddodd"]["chosen"]["top1"]),
             SpinOOFitTwo=pc(s["oddodd"]["chosen"]["top2"]),
             SpinNdeg=f"{s['near_degenerate']['n']}", SpinDegCut=f"{s['near_degenerate']['cut_keV']:.0f}",
             SpinDegHit=pc(s["near_degenerate"]["top1_near"]), SpinDegRest=pc(s["near_degenerate"]["top1_rest"]),
             SpinSure=f"{s['p_sure']:g}",
             SpinSureCv=f"{s['calibration']['cv']['n']}", SpinSureCvHit=f"{s['calibration']['cv']['hits']}",
             SpinSureEx=f"{s['calibration']['extrapolation']['n']}",
             SpinSureExHit=f"{s['calibration']['extrapolation']['hits']}",
             SpinZfit=f"{s['z_max_fit']}", SpinDZ=f"{119 - s['z_max_fit']}",
             SpinAUniv=f"{s['universal']['a']:.2f}")
    for src, tag in (("FRDM2012", "Frdm"), ("WS4", "WsFour")):
        V[f"SpinSo{tag}"] = f"{100 * (P[src]['p']['s'] - 1):.0f}"
        V[f"SpinA{tag}"] = f"{P[src]['p']['a']:.2f}"
    h5, h6 = s["heads"]["295"]["chosen"], s["heads"]["296"]["chosen"]
    j5 = max(h5["probs"], key=h5["probs"].get)
    V.update(SpinUueAfit=tex_jpi(j5), SpinUueAfitp=f"{h5['probs'][j5]:.3f}")
    r6 = sorted(h6["probs"], key=h6["probs"].get, reverse=True)
    for k, lab in enumerate(("A", "B", "C")):
        V[f"SpinUueBfit{lab}"] = tex_jpi(r6[k])
        V[f"SpinUueBfit{lab}p"] = f"{h6['probs'][r6[k]]:.2f}"

    def nu(cfg):                                     # "p1/2-[510] n5/2+[602]" -> "\nu 5/2^+[602]"
        m = re.search(r"n(\d+/2)([+-])(\[\d+\])", cfg)
        return rf"\nu {m.group(1)}^{m.group(2)}{m.group(3)}"
    V["SpinUueBnuWsFour"] = nu(h6["by_shape"]["WS4"]["config"])
    V["SpinUueBnuFrdm"] = nu(h6["by_shape"]["FRDM2012"]["config"])
    V["SpinUueBtopWsFour"] = tex_jpi(h6["by_shape"]["WS4"]["jpi"])
    V["SpinUueBtopFrdm"] = tex_jpi(h6["by_shape"]["FRDM2012"]["jpi"])
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pcnprior_v2")
    ap.add_argument("--out", default=None, help="output directory (default: paper/prereg_50Ti249Bk)")
    ap.add_argument("--date", default=None,
                    help="date of the frozen prediction for \\Date (default: today; the files of 2026-12-13: 2026-12-13)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    out = CAL / args.variant
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.loads((out / "settings.json").read_text())
    ev = pd.read_csv(out / "evidence.csv")
    if "evap" not in ev:
        ev["evap"] = "WE"
    pr = pd.read_csv(out / "predictions.csv")
    th = pd.read_csv(out / "predictions_thin.csv")
    for d in (pr, th):
        if "models" not in d:
            d["models"] = "all"
    v51 = pr[(pr.reaction == "51V+248Cm") & (pr.models == "all") & (pr.xn.astype(str) == "sum")]
    pr, th = pr[pr.reaction == RX], th[th.reaction == RX]
    sh = pd.read_csv(out / "sheet_summary.csv")
    sh = sh[sh.reaction == RX].set_index("xn")
    ch = pd.read_csv(out / "sheet_chains.csv")
    ch = ch[ch.reaction == RX]
    fp = pd.read_csv(out / "fit_points.csv")
    loo = loo_bma(out, ev)
    alt = sh.alt_variant.dropna().iloc[0] if "alt_variant" in sh and sh.alt_variant.notna().any() else None
    tha = None
    if alt is not None:
        tha = pd.read_csv(CAL / alt / "predictions_thin.csv", dtype={"xn": str})
        tha = tha[tha.reaction == RX]

    # machine-readable files
    cols = ["models", "xn", "p2p5", "p16", "med", "p84", "p97p5", "P_gt_10fb"]
    t1 = pr[["E_entry", "E_lab_mid", "Estar_mid"] + cols].rename(columns={"med": "p50"})
    t2 = th[["E_lab_mid", "Estar_mid"] + cols].rename(columns={"med": "p50"})
    f1, f2 = OUT / "prediction_50Ti249Bk_target.csv", OUT / "prediction_50Ti249Bk_thin.csv"
    hdr = (f"# 50Ti+249Bk -> 299119*: predicted sigma_xn (fb), quantiles p2p5..p97p5 of the posterior predictive "
           f"distribution; models = all (Bayesian model average), WE, HF. Calibration variant {args.variant}.\n")
    f1.write_text(hdr + "# averaged over a 0.5 mg/cm2 249Bk layer on a 0.68 mg/cm2 Ti backing; E_entry = beam energy "
                  "before the backing; E_lab_mid = mean beam energy in the Bk layer; Estar_mid = E_cm(mid) + Q_med.\n"
                  + t1.to_csv(index=False, float_format="%.4g"))
    f2.write_text(hdr + "# thin target: sigma at the beam energy E_lab_mid; Estar_mid = E_cm + Q_med.\n"
                  + t2.to_csv(index=False, float_format="%.4g"))
    (OUT / "SHA256SUMS").write_text(f"{sha(f1)}  {f1.name}\n{sha(f2)}  {f2.name}\n")

    # values.tex
    V = {}
    V["Variant"] = args.variant.replace("_", r"\_")
    V["Date"] = args.date or dt.date.today().isoformat()
    V["Ndata"] = len(fp.drop_duplicates(["reaction", "xn", "Ecm", "sigma_pb"]))
    V["Nrx"] = fp.reaction.nunique()
    V["Nlim"] = int(ev.nlim.iloc[0])
    V["Nmodels"] = len(ev)
    V["LOOrms"] = f"{loo['rms']:.2f}"
    V["LOOfactor"] = f"{10 ** loo['rms']:.1f}"
    V["LOOxThree"] = f"{100 * loo['x3']:.0f}"
    V["LOOinNinetyFive"] = f"{100 * loo['in95']:.0f}"
    V["LOOn"] = loo["n"]
    V["LOOnrx"] = loo["nrx"]
    from .loo_reaction import paper_values                   # reaction-level test of the LOO predictions
    V.update(paper_values(args.variant))
    from . import ti_shape                                  # ⁵⁰Ti shape: count test, xb and E* offset
    V.update(ti_shape.paper_values())
    for e in ("WE", "HF"):
        V[f"Weight{e}"] = f"{ev[ev.evap == e].weight.sum():.2f}"
    best = ev.loc[ev.weight.idxmax()]
    V["BestModel"] = f"{best.trend}, {best['var'].replace('_', '-')}, {best.set}, {best.evap}"
    if (ev.evap == "HF").any():                                   # moment-of-inertia factor, HF sub-mixture
        draws = []
        for _, e in ev[ev.evap == "HF"].iterrows():
            post = np.load(out / f"posterior_{model_tag(e.trend, e['var'], e.set, e.evap)}.npy")
            k = pnames(e.trend, e.evap).index("inertia")
            n = int(round(4000 * e.weight / ev[ev.evap == "HF"].weight.sum()))
            if n:
                draws.append(post[np.random.default_rng(3).integers(0, len(post), n), k])
        q = np.percentile(np.concatenate(draws), [16, 50, 84])
        V["Inertia"] = f"{q[1]:.2f}"
        V["InertiaLo"], V["InertiaHi"] = f"{q[0]:.2f}", f"{q[2]:.2f}"
    for x in ("2n", "3n", "4n", "5n"):
        r = sh.loc[x]
        R = ROMAN[x[0]]
        V[f"E{R}Entry"] = f"{r.E_entry:.0f}"
        V[f"E{R}Mid"] = f"{r.E_lab_mid:.0f}"
        V[f"Estar{R}"] = f"{r.Estar_mid:.0f}"
        V[f"Sig{R}"] = fmt_sig(r.sigma_med_fb)
        V[f"Sig{R}Lo"], V[f"Sig{R}Hi"] = fmt_sig(r.sigma_16), fmt_sig(r.sigma_84)
        V[f"Sig{R}NinetySeven"] = fmt_sig(r.sigma_97p5)
        V[f"P{R}TenFb"] = f"{100 * r.P_gt_10fb:.0f}"
        V[f"Days{R}"] = f"{r.days_per_event_1pmuA * EFF / EFF_TAB:.0f}"
        V[f"Brho{R}"] = f"{r.Brho_He:.2f}"
        t = th[(th.models == "all") & (th.xn == x[0])]
        b = t.loc[t.med.idxmax()]
        V[f"Thin{R}Elab"] = f"{b.E_lab_mid:.0f}"
        V[f"Thin{R}Sig"] = fmt_sig(b.med)
    # structural alternative (FBD form of P_CN): σ at the same energy and at its own optimum
    for x in ("3n", "4n"):
        R, r = ROMAN[x[0]], sh.loc[x]
        ok = alt is not None and pd.notna(r.get("sigma_alt_med", np.nan))
        V[f"Sig{R}Alt"] = fmt_sig(r.sigma_alt_med) if ok else "n/a"
        V[f"Sig{R}AltLo"] = fmt_sig(r.sigma_alt_16) if ok else "n/a"
        V[f"Sig{R}AltHi"] = fmt_sig(r.sigma_alt_84) if ok else "n/a"
        V[f"Sig{R}AltOpt"] = fmt_sig(r.sigma_alt_opt) if ok else "n/a"
        V[f"Estar{R}AltOpt"] = f"{r.Estar_alt_opt:.0f}" if ok else "n/a"
        V[f"AltRatio{R}"] = f"{r.sigma_med_fb / r.sigma_alt_med:.1f}" if ok else "n/a"
    # second energy, E* ≈ 41 MeV (experiment_design.REF_ESTAR: highest measured 50Ti+242Pu cross section): thick-target
    # sigma at the entrance energy whose mid-target E* is closest to 41 MeV, and the stage-7 prospects at DGFRS-2
    a = pr[pr.models == "all"].assign(xc=lambda t: t.xn.astype(str))
    for x in ("3", "4"):
        d = a[a["xc"] == x].reset_index(drop=True)
        q = d.iloc[int((d.Estar_mid - 41.0).abs().values.argmin())]
        R = ROMAN[x]
        if x == "3":
            V["EFortyOneEntry"], V["EstarFortyOne"] = f"{q.E_entry:.0f}", f"{q.Estar_mid:.0f}"
        V[f"Sig{R}FortyOne"] = fmt_sig(q.med)
        V[f"Sig{R}FortyOneLo"], V[f"Sig{R}FortyOneHi"] = fmt_sig(q.p16), fmt_sig(q.p84)
        V[f"Ratio{R}FortyOne"] = f"{sh.loc[x + 'n'].sigma_med_fb / q.med:.1f}"
        if alt is not None and (CAL / alt / "predictions.csv").exists():   # FBD alternative at the same E*
            pa = pd.read_csv(CAL / alt / "predictions.csv")
            pa = pa[(pa.reaction == RX) & (pa.models == "all") & (pa.xn.astype(str) == x)].reset_index(drop=True)
            qa = pa.iloc[int((pa.Estar_mid - q.Estar_mid).abs().values.argmin())]
            V[f"Sig{R}AltFortyOne"] = fmt_sig(qa.med)
            V[f"AltRatio{R}FortyOne"] = f"{q.med / qa.med:.1f}"
    for k in ("PoneOpt", "PoneFortyOne", "DaysHalfOpt", "DaysHalfFortyOne", "EstarOptDesign", "EstarRefDesign",
              "DesignLayer", "BeamPmua", "SigMeanFortyOne", "MuDoseJinr", "DoseHalfFortyOne", "BkDecayLoss",
              "BkHalfLife"):
        V[k] = "n/a"
    dsf = out / "design_summary.csv"
    if dsf.exists():
        dd = pd.read_csv(dsf)
        dd = dd[(dd.reaction == RX) & (dd.facility == "DGFRS-2")]
        if len(dd) and "Eref_P1" in dd and pd.notna(dd.iloc[0].Eref_P1):
            r = dd.iloc[0]
            fd = lambda t: f"{t:.0f}" if np.isfinite(t) else r"$>10^5$"          # noqa: E731
            V["PoneOpt"], V["PoneFortyOne"] = f"{r.P1:.2f}", f"{r.Eref_P1:.2f}"
            V["DaysHalfOpt"], V["DaysHalfFortyOne"] = fd(r.days_P50), fd(r.Eref_days_P50)
            V["EstarOptDesign"], V["EstarRefDesign"] = f"{r.Estar_mid:.0f}", f"{r.Eref_Estar:.0f}"
            V["DesignLayer"] = f"{r.d:g}"
            dose100 = r.I_pmua * PMUA * 86400 * 100.0                        # ions in the 100 design days
            V["BeamPmua"] = f"{r.I_pmua:g}"
            V["SigMeanFortyOne"] = fmt_sig(r.Eref_sigma_fb)                 # posterior mean of the target average
            V["MuDoseJinr"] = f"{r.Eref_mu_mean * JINR_DOSE / dose100:.2f}"
            dh = r.I_pmua * PMUA * 86400 * r.Eref_days_P50
            e = int(np.floor(np.log10(dh)))
            V["DoseHalfFortyOne"] = rf"{dh / 10 ** e:.1f}\times10^{{{e}}}"
            lt = np.log(2) * 100.0 / BK249_T12_D                              # ²⁴⁹Bk decay over 100 days
            V["BkDecayLoss"] = f"{100 * (1 - (1 - np.exp(-lt)) / lt):.0f}"
            V["BkHalfLife"] = f"{BK249_T12_D:g}"
    # LOO of the two P_CN forms: factor by which left-out data exceed the prediction, per beam
    lf = CAL / "fbd_loo" / "loo_bma_by_evap.csv"
    for k in ("LooAbRms", "LooFbdRms", "LooAbTi", "LooAbCr", "LooFbdTi", "LooFbdCr", "LooTiN", "LooFbdWeight"):
        V[k] = "n/a"
    if lf.exists():
        lb = pd.read_csv(lf)
        lb["proj"] = lb.reaction.str.extract(r"^(\d+[A-Za-z]+)")[0]
        for e, tag in (("WE", "Ab"), ("WE+FBD", "Fbd")):
            g = lb[lb.evap == e]
            V[f"Loo{tag}Rms"] = f"{np.sqrt(np.mean(g.res ** 2)):.2f}"
            for pj, ptag in (("50Ti", "Ti"), ("54Cr", "Cr")):
                V[f"Loo{tag}{ptag}"] = f"{10 ** g[g.proj == pj].res.mean():.1f}"
        V["LooTiN"] = int((lb[lb.evap == "WE"].proj == "50Ti").sum())
        el = pd.read_csv(CAL / "fbd_loo" / "evidence.csv")
        wl = np.exp(el.logz - el.logz.max())
        V["LooFbdWeight"] = f"{wl[el.evap == 'WE+FBD'].sum() / wl.sum():.2f}"
    # shape check on 50Ti+242Pu (PRC 113, 014614): model sigma_sum(E* 36)/sigma_sum(E* 41), thin target, from a copy of
    # this variant run by shesim.predict with --reactions 50Ti+242Pu --thin 50Ti+242Pu (directory <variant>_pu242)
    pf = CAL / f"{args.variant}_pu242" / "predictions_thin.csv"
    if pf.exists():
        pu = pd.read_csv(pf, dtype={"xn": str})
        pu = pu[(pu.reaction == "50Ti+242Pu") & (pu.models == "all") & (pu.xn == "sum")].set_index("Estar_mid")
        V["PuRatio"] = f"{pu.loc[36, 'med'] / pu.loc[41, 'med']:.1f}"
        V["PuPeakEstar"] = f"{pu.med.idxmax():.0f}"
    else:
        V["PuRatio"] = V["PuPeakEstar"] = "n/a"
    s = th[(th.models == "all") & (th.xn == "sum")]
    k = (s.E_lab_mid - TASCA[0]).abs().idxmin()
    V["TascaSum"], V["TascaSumHi"] = fmt_sig(s.loc[k, "med"]), fmt_sig(s.loc[k, "p97p5"])
    V.update(spin_values())
    V.update(check_values(out))
    V.update(physics_values(out, args.variant, th))
    if len(v51):                       # ⁵¹V+²⁴⁸Cm: maximum of the summed median, vs the preliminary RIKEN limit
        j = v51.med.idxmax()
        V["VCmMed"], V["VCmHi"] = fmt_sig(v51.loc[j, "med"]), fmt_sig(v51.loc[j, "p97p5"])
        V["VCmEstar"] = f"{v51.loc[j, 'Estar_mid']:.0f}"
    else:
        V["VCmMed"] = V["VCmHi"] = V["VCmEstar"] = "n/a"
    brk = lambda h: r"\allowbreak ".join(h[i:i + 8] for i in range(0, len(h), 8))         # noqa: E731
    V["ShaTarget"], V["ShaThin"] = brk(sha(f1)), brk(sha(f2))
    V["TargetMg"] = f"{AN_LAYER_MGCM2:g}"
    V["EffTab"] = f"{EFF_TAB:g}"
    V["Emu"], V["Qsource"] = st.get("emu", "v1"), st.get("qsource", "screen")
    (OUT / "values.tex").write_text("% generated by python -m shesim.prereg; do not edit\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in V.items()))

    # tables
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\hline\hline",
             r"Channel & $E_\mathrm{entry}$ & $E_\mathrm{lab}^\mathrm{mid}$ & $E^*$ & $\sigma$ (fb) & 68\,\% & "
             r"97.5\,\% & days/event \\",
             r" & (MeV) & (MeV) & (MeV) & median & interval & quantile & at 1\,p$\mu$A \\ \hline"]
    for x in ("2n", "3n", "4n", "5n"):
        r = sh.loc[x]
        lines.append(f"{x} ($^{{{r['product'][:3]}}}$119) & {r.E_entry:.0f} & {r.E_lab_mid:.0f} & {r.Estar_mid:.0f} & "
                     f"{fmt_sig(r.sigma_med_fb)} & {fmt_sig(r.sigma_16)}--{fmt_sig(r.sigma_84)} & "
                     f"{fmt_sig(r.sigma_97p5)} & {r.days_per_event_1pmuA * EFF / EFF_TAB:,.0f} \\\\".replace(",", "\\,"))
    lines += [r"\hline\hline", r"\end{tabular}"]
    (OUT / "tab_optimum.tex").write_text("\n".join(lines) + "\n")

    t = th[th.models == "all"].pivot_table(index=["E_lab_mid", "Estar_mid"], columns="xn",
                                            values=["med", "p16", "p84", "p2p5", "p97p5"])
    lines = [r"\begin{tabular}{rrccc}", r"\hline\hline",
             r"$E_\mathrm{lab}^\mathrm{mid}$ (MeV) & $E^*$ (MeV) & $\sigma_{3n}$ (fb) & $\sigma_{4n}$ (fb) & "
             r"$\sigma_{2n}+\dots+\sigma_{5n}$ (fb) \\ \hline"]
    for (el, es), r in t.iterrows():
        if es < 28 or es > 50 or int(round(es)) % 2:
            continue
        cell = lambda x: (r"$<$0.01" if r[("p97p5", x)] < 0.01 else                               # noqa
                          f"{fmt_sig(r[('med', x)])} [{fmt_sig(r[('p16', x)])}--{fmt_sig(r[('p84', x)])}]"
                          f" ({fmt_sig(r[('p2p5', x)])}--{fmt_sig(r[('p97p5', x)])})")
        lines.append(f"{el:.1f} & {es:.0f} & {cell('3')} & {cell('4')} & {cell('sum')} \\\\")
    lines += [r"\hline\hline", r"\end{tabular}"]
    (OUT / "tab_thin.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{llllll}", r"\hline\hline",
             r"Nucleus & status & $T_{1/2}$ & decay & $Q_\alpha$ (MeV) & $E_\alpha$ (MeV) \\ \hline"]
    for c, g in ch.groupby("channel"):
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{c} chain}}}} \\")
        for r in g.sort_values("step").itertuples():
            A, sym = int(r.A), r.nucleus[len(str(int(r.A))):]
            nuc = f"$^{{{A}}}${sym}"
            if r.known:
                t12, stat = f"{r.T12_s:.3g} s", "measured"
            else:
                t12, stat = f"{r.T12_s:.2g} s [{r.T12_16:.1g}, {r.T12_84:.1g}]", "predicted"
            mode = "SF" if r.b_SF >= 0.5 else r"$\alpha$"
            lines.append(f"{nuc} & {stat} & {t12} & {mode} & {r.Qa:.2f} & {r.Ea:.2f} \\\\")
    lines += [r"\hline\hline", r"\end{tabular}"]
    (OUT / "tab_chain.tex").write_text("\n".join(lines) + "\n")

    # robustness of the prediction across the sensitivity variants
    VARS = [(args.variant, "production"), (f"{args.variant}_tau13", r"$\tau\times1.3$"),
            (f"{args.variant}_tau185", r"$\tau\times1.85$"), (f"{args.variant}_xb", r"barrier $x_b$ (WE)"),
            (f"{args.variant}_pois3", r"Poisson, $n\leq3$ (WE)"),
            (f"{args.variant}_eauth", r"data at authors' $Q$ (WE)"),
            (f"{args.variant}_xb_eauth", r"$x_b$ and authors' $Q$ (WE)"),
            (f"{args.variant}_fbd", r"FBD $P_\mathrm{CN}$ (alternative)")]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\hline\hline",
             r"Variant & \multicolumn{2}{c}{3n maximum} & \multicolumn{2}{c}{3n at $E^*\approx41$\,MeV} & "
             r"\multicolumn{2}{c}{DGFRS-2, $P(N\geq1)$} \\",
             r" & $\sigma$ (fb) & $E^*$ & $\sigma$ (fb) & 68\,\% & optimum & $E^*\approx41$ \\ \hline"]
    rob = []
    for v, lab in VARS:
        try:
            p_ = pd.read_csv(CAL / v / "predictions.csv", dtype={"xn": str})
            ds = pd.read_csv(CAL / v / "design_summary.csv")
        except FileNotFoundError:
            continue
        p_ = p_[(p_.reaction == "50Ti+249Bk") & (p_.models == "all") & (p_.xn == "3")].sort_values("Estar_mid")
        i = int(p_.med.values.argmax())
        j = int((p_.Estar_mid - 41).abs().values.argmin())
        d_ = ds[(ds.reaction == "50Ti+249Bk") & (ds.facility == "DGFRS-2")].iloc[0]
        rob.append(dict(v=v, smax=p_.med.values[i], emax=p_.Estar_mid.values[i], s41=p_.med.values[j],
                        p1=d_.P1, p41=d_.Eref_P1))
        lines.append(f"{lab} & {fmt_sig(p_.med.values[i])} & {p_.Estar_mid.values[i]:.0f} & {fmt_sig(p_.med.values[j])} & "
                     f"{fmt_sig(p_.p16.values[j])}--{fmt_sig(p_.p84.values[j])} & {d_.P1:.2f} & {d_.Eref_P1:.2f} \\\\")
    lines += [r"\hline\hline", r"\end{tabular}"]
    (OUT / "tab_robust.tex").write_text("\n".join(lines) + "\n")
    if rob:
        rb = pd.DataFrame(rob)
        V2 = dict(RobSigFortyOneMin=fmt_sig(rb.s41.min()), RobSigFortyOneMax=fmt_sig(rb.s41.max()),
                  RobPoneFortyOneMin=f"{rb.p41.min():.2f}", RobPoneFortyOneMax=f"{rb.p41.max():.2f}",
                  RobSigMaxMin=fmt_sig(rb.smax.min()), RobSigMaxMax=fmt_sig(rb.smax.max()),
                  RobPoneMin=f"{rb.p1.min():.2f}", RobPoneMax=f"{rb.p1.max():.2f}",
                  RobEmaxMin=f"{rb.emax.min():.0f}", RobEmaxMax=f"{rb.emax.max():.0f}", RobN=str(len(rb)))
        with open(OUT / "values.tex", "a") as fh:
            fh.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in V2.items()))

    fig(pr, th, OUT / "fig_prediction", tha)
    print(json.dumps({k: str(v) for k, v in V.items()}, indent=0)[:2500])
    print("→", OUT)


if __name__ == "__main__":
    main()
