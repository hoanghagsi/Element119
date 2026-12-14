"""Local refit of the Woods-Saxon parameters to the measured ground-state J^π of odd-A actinides, with cross-validation.

Why
  With the universal parameters (shesim.spin_ws) about half of the odd-A ground states are missed, and the misses are
  systematic near-degeneracies: the measured state lies 0.06 MeV (median), at most 0.23 MeV, above the predicted one,
  and the same pairs fail along whole chains (π7/2−[514] vs π1/2−[521] for Md, π7/2+[633] vs π3/2−[521] for Bk and Es,
  ν7/2−[743] vs ν1/2+[631] at N = 143-145, ν7/2+[613] / ν9/2+[615] vs ν1/2+[620] / ν3/2+[622] at N = 155-157).
  Such errors come from the positions of a few spherical sub-shells. Chasman et al. (Rev. Mod. Phys. 49, 833 (1977);
  Phys. Lett. B 392, 255 (1997)) fixed the parameters of a Woods-Saxon potential on actinide single-particle states for
  the same reason.

Model
  * Free parameters, separately for protons and neutrons (q = p, n): spin-orbit scale s_q (λ_q = s_q λ_q^univ),
    radius shift δr_q (added to r0 and r0_so) and diffuseness a_q (= a_so). V0 and κ keep their universal values.
    Odd-Z nuclei fix the proton set and odd-N nuclei the neutron set, so the two fits are independent.
  * Likelihood of nucleus i: P_i = Σ_{k: J^π_k measured} exp(−E_k/T) / Σ_k exp(−E_k/T) over its one-quasiparticle
    states (E_k ≤ 2 MeV above the lowest); loss = −Σ w_i ln P_i + ½ Σ_j ((x_j − x_j^univ)/(k σ_j))², w = 1 for firm and
    0.5 for tentative assignments, σ = (0.10, 0.05 fm, 0.05 fm) (the spread of published Woods-Saxon sets), prior
    scale k = --prior (0: no prior); T is profiled in the fit.
  * T for predictions and scores is chosen by cross-validation (maximum of the pooled out-of-sample log-likelihood),
    so that the J^π probabilities are calibrated out of sample.
  * Shapes: WS4 and FRDM2012 tables (fitted separately); the ensemble averages the two probability distributions.
  * Odd-odd nuclei are not fitted: they test the refitted sets through the Gallagher-Moszkowski coupling, with
    T_pair = (T_p² + T_n²)^½.

Validation (all out of sample)
  * extrapolation: fit on Z ≤ 98, test on Z ≥ 99 (the direction of element 119);
  * k-fold cross-validation over nuclei (random folds, seed 1);
  * scores: top-1 and top-2 accuracy (most probable J^π, two most probable), mean log-probability of the measured J^π.

Chosen model (--summary)
  Refitted protons (prior k = 1), universal neutrons: the neutron refit does not improve the out-of-sample scores of
  odd-N nuclei, also with a β2 scale and a β4 shift fitted (--shape-fit). Ensemble of the two shape sets.

Run:  python -m shesim.spin_fit [--workers 64] [--folds 5] [--prior 1.0] [--tag NAME]
      python -m shesim.spin_fit --summary [--tag prior1]     (no fit: scores of the chosen model from fit_<tag>)
Out:  results/spin/fit_<tag>/{params.json, scores.csv, oos.csv, oddodd.csv, chain_probs.csv}
      --summary: results/spin/fit_<tag>/chosen_{oos,oddodd,chain_states,chain_probs}.csv and
      results/spin/fit_summary.json (read by shesim.prereg)
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from . import spin_ws as S

EMAX_QP = 2.0                               # MeV, quasiparticle window of the likelihood
NAMES = ("s", "dr", "a")
X0 = np.array([1.0, 0.0, 0.70])             # universal values
SIG = np.array([0.10, 0.05, 0.05])          # prior widths (k = 1)
LO = np.array([0.60, -0.20, 0.45])
HI = np.array([1.40, 0.20, 0.95])
STEP = np.array([0.08, 0.04, 0.05])         # initial simplex
# --shape-fit (diagnostic): two more parameters, a scale f2 of the tabulated β2 and a shift d4 of β4
X0S, SIGS = np.r_[X0, 1.0, 0.0], np.r_[SIG, 0.05, 0.02]
LOS, HIS, STEPS = np.r_[LO, 0.80, -0.06], np.r_[HI, 1.20, 0.06], np.r_[STEP, 0.04, 0.015]
SHAPES = ("WS4", "FRDM2012")
TGRID = np.geomspace(0.01, 1.0, 121)        # MeV


def params_from(xp, xn):
    """Full WS parameter dict from the proton and neutron vectors (s, δr, a)."""
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in S.UNIVERSAL.items()}
    for iso, x in (("p", xp), ("n", xn)):
        s, dr, a = (float(v) for v in x)
        u = S.UNIVERSAL[iso]
        q[iso].update(lam=u["lam"] * s, r0=u["r0"] + dr, r0so=u["r0so"] + dr, a=a, aso=a)
    return q


def qp_states(task):
    """[(E_k, J^π_k, label_k)] of the 1-qp states of the odd isospin of nucleus (Z, A) for parameter vector x."""
    Z, A, shape, iso, x, nmax = task
    if len(x) == 5:
        shape = S.Shape(shape.b2 * x[3], shape.b4 + x[4], shape.b6)
    par = params_from(x[:3], X0) if iso == "p" else params_from(X0, x[:3])
    lev = S.spectrum(Z, A - Z, shape, iso, params=par, nmax=nmax)
    q, _ = S.quasiparticles(lev, Z if iso == "p" else A - Z, 12.0 / math.sqrt(A))
    return [(e, S.jpi_str(l.two_omega, l.parity), l.label) for e, l in q if e <= EMAX_QP]


def probs(states, T):
    """{J^π: probability} from the state energies at temperature T."""
    E = np.array([s[0] for s in states])
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    out = {}
    for wi, (_, j, _) in zip(w, states):
        out[j] = out.get(j, 0.0) + wi
    return out


def logp(states, opts, T):
    p = probs(states, T)
    return math.log(max(sum(p.get(j, 0.0) for j in opts), 1e-300))


def score_probs(plist, opts_list, tents):
    """top-1, top-2 and mean log P from a list of {J: p} and the measured option sets."""
    t1 = t2 = 0
    lp = []
    for p, opts in zip(plist, opts_list):
        r = sorted(p, key=p.get, reverse=True)
        t1 += r[0] in opts
        t2 += any(j in opts for j in r[:2])
        lp.append(math.log(max(sum(p.get(j, 0.0) for j in opts), 1e-300)))
    n = len(plist)
    return dict(n=n, top1=t1 / n if n else np.nan, top2=t2 / n if n else np.nan, mean_logp=float(np.mean(lp)) if n else np.nan)


def weighted_ll(states_list, nuc, T):
    return sum((0.5 if n[3] else 1.0) * logp(st, n[2], T) for st, n in zip(states_list, nuc))


def profile_T(states_list, nuc):
    r = minimize_scalar(lambda lt: -weighted_ll(states_list, nuc, math.exp(lt)),
                        bounds=(math.log(0.005), math.log(1.0)), method="bounded")
    return math.exp(r.x), r.fun


class Fitter:
    def __init__(self, pool, nmax, prior, shape_fit=False):
        self.pool, self.nmax, self.prior = pool, nmax, prior
        self.x0, self.sig, self.lo, self.hi, self.step = ((X0S, SIGS, LOS, HIS, STEPS) if shape_fit
                                                          else (X0, SIG, LO, HI, STEP))

    def states(self, nuc, shapes, iso, x):
        tasks = [(Z, A, shapes[(Z, A)], iso, tuple(x), self.nmax) for Z, A, _, _ in nuc]
        return list(self.pool.map(qp_states, tasks, chunksize=1))

    def fit(self, nuc, shapes, iso, maxfev=160):
        nev = [0]

        def loss(x):
            if np.any(x < self.lo) or np.any(x > self.hi):
                return 1e9
            nev[0] += 1
            _, L = profile_T(self.states(nuc, shapes, iso, x), nuc)
            if self.prior > 0:
                L += 0.5 * float(np.sum(((x - self.x0) / (self.prior * self.sig)) ** 2))
            return L

        d = len(self.x0)
        simplex = np.array([self.x0] + [self.x0 + np.eye(d)[i] * self.step[i] for i in range(d)])
        r = minimize(loss, self.x0, method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, maxfev=maxfev, xatol=2e-3, fatol=0.02))
        return r.x, nev[0]


def nuclei():
    exp = S.nubase_jpi()
    keys = sorted(k for k in exp if 92 <= k[0] <= 110 and k[1] - k[0] >= 142)
    odd_p = [(Z, A, *exp[(Z, A)]) for Z, A in keys if Z % 2 and not (A - Z) % 2]
    odd_n = [(Z, A, *exp[(Z, A)]) for Z, A in keys if (A - Z) % 2 and not Z % 2]
    oo = [(Z, A, *exp[(Z, A)]) for Z, A in keys if Z % 2 and (A - Z) % 2]
    return odd_p, odd_n, oo


def oo_states(Z, A, shape, par, nmax):
    r = S.predict(Z, A, shape, params=par, nmax=nmax, ewin=0.0)
    out = []
    for e, j, lab in r["states"]:
        if e > EMAX_QP:
            continue
        if j.startswith("0/1"):                        # K = 0: J = 0 or 1, counted as both
            out += [(e, "0" + j[-1], lab), (e, "1" + j[-1], lab)]
        else:
            out.append((e, j, lab))
    return out


def enc(states):
    return ";".join(f"{j}@{e:.4f}@{lab}" for e, j, lab in states)


def dec(s):
    return [(float(e), j, lab) for j, e, lab in (t.split("@") for t in s.split(";"))]


CHOSEN = dict(p="refit", n="universal")     # parameter set per odd isospin in the chosen model
SUMMARY_TAG = "prior1"
P_SURE = 0.9                                 # "confident" prediction: probability of the top J^π above this
DEGEN_KEV = 50.0                             # measured state of another J^π closer than this to the ground state


def nubase_excited():
    """{(Z, A): [(E_x in keV, {J^π options})]} of the measured excited states (isomers) listed in NUBASE2020."""
    out = {}
    with open(S.DATA / "ame2020" / "nubase_4.mas20.txt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 100 or line[7] == "0":
                continue
            try:
                ex = float(line[42:54].strip())
            except ValueError:                       # "non-exist" and similar
                continue
            r = S.parse_jpi(line[88:102])
            if r:
                out.setdefault((int(line[4:7]), int(line[0:3])), []).append((ex, r[0]))
    return out


def ensemble(plist):
    """Average of {J^π: p} distributions (one per shape set)."""
    keys = set().union(*plist)
    return {j: float(np.mean([p.get(j, 0.0) for p in plist])) for j in keys}


def summarize(tag=SUMMARY_TAG, nmax=14, nmax_chain=16):
    """Out-of-sample scores, calibration and near-degeneracies of the chosen model and of the universal parameters
    (from the fit outputs of run <tag>, no refit), the odd-odd test and the J^π of the heads of the 3n and 4n chains."""
    import pandas as pd
    d = S.OUT / f"fit_{tag}"
    meta = json.loads((d / "params.json").read_text())
    P = meta["params"]
    Tq = lambda src, iso, lab: P[src][iso]["T_refit" if lab == "refit" else "T_universal"]      # noqa: E731
    R = pd.read_csv(d / "oos.csv")
    R = R[R.split.isin(["cv", "extrapolation"])].copy()
    R["p"] = [probs(dec(s), Tq(sh, i, l)) for s, sh, i, l in zip(R.states, R["shape"], R.iso, R.params)]
    exc = nubase_excited()
    rows = []
    for model in ("universal", "chosen"):
        want = {"p": "universal", "n": "universal"} if model == "universal" else CHOSEN
        m = R[[want[i] == l for i, l in zip(R.iso, R.params)]]
        for (split, Z, A), h in m.groupby(["split", "Z", "A"]):
            if len(h) != len(SHAPES):
                continue
            p = ensemble(list(h.p))
            opts = set(h.exp.iloc[0].split("|"))
            r = sorted(p, key=p.get, reverse=True)
            comp = [e for e, o in exc.get((Z, A), []) if not (o & opts)]
            rows.append(dict(model=model, split=split, Z=Z, A=A, iso=h.iso.iloc[0], exp=h.exp.iloc[0],
                             tentative=h.tentative.iloc[0], pred=r[0], ok=r[0] in opts,
                             ok2=any(j in opts for j in r[:2]), p_top=p[r[0]],
                             p_meas=sum(p.get(j, 0.0) for j in opts), comp_keV=min(comp) if comp else np.nan))
    O = pd.DataFrame(rows)
    O.to_csv(d / "chosen_oos.csv", index=False)

    def sc(g):
        return dict(n=int(len(g)), hits=int(g.ok.sum()), top1=float(g.ok.mean()), top2=float(g.ok2.mean()),
                    mean_logp=float(np.mean(np.log(np.maximum(g.p_meas, 1e-300)))))
    scores = {}
    for (model, split), g in O.groupby(["model", "split"]):
        scores.setdefault(model, {})[split] = {"all": sc(g), **{i: sc(h) for i, h in g.groupby("iso")}}
    ch = O[O.model == "chosen"]
    calib = {split: dict(n=int((g.p_top > P_SURE).sum()), hits=int(g[g.p_top > P_SURE].ok.sum()),
                         n_low=int((g.p_top <= 0.5).sum()), top1_low=float(g[g.p_top <= 0.5].ok.mean()))
             for split, g in ch.groupby("split")}
    cv = ch[ch.split == "cv"]
    near = cv.comp_keV < DEGEN_KEV
    degen = dict(cut_keV=DEGEN_KEV, n=int(near.sum()), top1_near=float(cv[near].ok.mean()),
                 top1_rest=float(cv[~near].ok.mean()),
                 nuclei=[f"{a}-{z}" for z, a in zip(cv[near].Z, cv[near].A)])

    # ------------------------------------------------ odd-odd test (never fitted) and chains, both parameter sets
    D = S.deformations()
    _, _, oo = nuclei()
    val, chain = [], []
    for src in SHAPES:
        sh, p = D[src], P[src]
        xp = np.array([p["p"][k] for k in NAMES])
        sets = {"universal": (S.UNIVERSAL, X0, X0, Tq(src, "p", "universal"), Tq(src, "n", "universal")),
                "chosen": (params_from(xp if CHOSEN["p"] == "refit" else X0, X0), xp if CHOSEN["p"] == "refit" else X0,
                           X0, Tq(src, "p", CHOSEN["p"]), Tq(src, "n", CHOSEN["n"]))}
        if CHOSEN["n"] == "refit":
            raise NotImplementedError("chosen model with refitted neutrons")
        for lab, (par, xpp, xnn, Tp, Tn) in sets.items():
            for Z, A, opts, tent in oo:
                if (Z, A) in sh:
                    st = oo_states(Z, A, sh[(Z, A)], par, nmax)
                    val.append(dict(shape=src, model=lab, Z=Z, A=A, opts=opts, p=probs(st, math.hypot(Tp, Tn))))
            for chn, nucs in S.CHAINS.items():
                for Z, A in nucs[:3]:                       # 119, Ts, Mc (the J^π of the measured Mc are unknown)
                    if (Z, A) not in sh:
                        continue
                    odd = [i for i, n in (("p", Z), ("n", A - Z)) if n % 2]
                    if len(odd) == 1:
                        i = odd[0]
                        st = qp_states((Z, A, sh[(Z, A)], i, tuple(xpp if i == "p" else xnn), nmax_chain))
                        T = Tp if i == "p" else Tn
                    else:
                        st, T = oo_states(Z, A, sh[(Z, A)], par, nmax_chain), math.hypot(Tp, Tn)
                    for j, pj in probs(st, T).items():
                        e, _, conf = next(s for s in st if s[1] == j)
                        chain.append(dict(chain=chn, Z=Z, A=A, shape=src, model=lab, jpi=j, prob=pj, E=e, config=conf))
    V = pd.DataFrame(val)
    oo_rows, ood = [], {}
    for lab, g in V.groupby("model"):
        PL, OL = [], []
        for (Z, A), h in g.groupby(["Z", "A"]):
            if len(h) == len(SHAPES):
                PL.append(ensemble(list(h.p)))
                OL.append(h.opts.iloc[0])
        s = score_probs(PL, OL, [])
        ood[lab] = s
        oo_rows += [dict(model=lab, Z=Z, A=A, exp="|".join(sorted(o)), pred=max(q, key=q.get),
                         p_meas=sum(q.get(j, 0.0) for j in o)) for (Z, A), q, o in
                    zip([k for k, h in g.groupby(["Z", "A"]) if len(h) == len(SHAPES)], PL, OL)]
    pd.DataFrame(oo_rows).to_csv(d / "chosen_oddodd.csv", index=False)
    C = pd.DataFrame(chain)
    C.to_csv(d / "chosen_chain_states.csv", index=False)
    avg = (C.groupby(["chain", "Z", "A", "model", "jpi"]).prob.sum() / len(SHAPES)).reset_index()
    avg = avg.sort_values(["chain", "A", "model", "prob"], ascending=[True, False, True, False])
    avg.to_csv(d / "chosen_chain_probs.csv", index=False)
    heads = {}
    for (Z, A, lab), g in avg[avg.Z == 119].groupby(["Z", "A", "model"]):
        top = {}
        for src in SHAPES:                                    # most probable state per shape set, with its config
            c = C[(C.Z == Z) & (C.A == A) & (C.model == lab) & (C["shape"] == src)].sort_values("prob").iloc[-1]
            top[src] = dict(jpi=c.jpi, prob=float(c.prob), config=c.config)
        heads.setdefault(str(A), {})[lab] = dict(probs={j: float(q) for j, q in zip(g.jpi, g.prob) if q >= 0.01},
                                                 by_shape=top)
    par = {src: {i: {k: P[src][i][k] for k in NAMES + ("T_refit", "T_universal")} for i in P[src]} for src in SHAPES}
    summ = dict(tag=tag, prior=meta["prior"], chosen=CHOSEN, universal=dict(zip(NAMES, map(float, X0))),
                params=par, p_sure=P_SURE, scores=scores, calibration=calib, near_degenerate=degen, oddodd=ood,
                z_max_fit=int(O[O.iso == "p"].Z.max()), heads=heads)
    (S.OUT / "fit_summary.json").write_text(json.dumps(summ, indent=1))
    for model in scores:
        for split in scores[model]:
            print(model, split, {i: f"{v['hits']}/{v['n']}" for i, v in scores[model][split].items()})
    print("calibration", calib, "\nnear-degenerate", degen, "\nodd-odd", ood)
    print(avg[(avg.Z == 119) & (avg.prob > 0.04)].round(3).to_string(index=False))


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="no fit: chosen-model scores and chains from fit_<tag>")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--nmax", type=int, default=14)
    ap.add_argument("--nmax-chain", type=int, default=16)
    ap.add_argument("--maxfev", type=int, default=160)
    ap.add_argument("--prior", type=float, default=1.0, help="prior scale k (0: no prior)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--iso", default="p,n", help="isospins to fit (p, n or p,n)")
    ap.add_argument("--shape-fit", action="store_true", help="diagnostic: also fit a β2 scale and a β4 shift")
    args = ap.parse_args()
    if args.summary:
        summarize(args.tag or SUMMARY_TAG, args.nmax, args.nmax_chain)
        return
    tag = args.tag or f"prior{args.prior:g}"
    out = S.OUT / f"fit_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    D = S.deformations()
    odd_p, odd_n, oo = nuclei()
    rng = np.random.default_rng(1)
    rec, fits = [], []
    params = {}
    with ProcessPoolExecutor(args.workers) as pool:
        F = Fitter(pool, args.nmax, args.prior, args.shape_fit)
        x0 = F.x0
        for src in SHAPES:
            sh = D[src]
            params[src] = {}
            for iso, nuc in (("p", odd_p), ("n", odd_n)):
                if iso not in args.iso.split(","):
                    continue
                nuc = [n for n in nuc if (n[0], n[1]) in sh]
                Zof = np.array([n[0] for n in nuc])
                fold = rng.permutation(np.arange(len(nuc)) % args.folds)
                splits = [("extrapolation", Zof <= 98, Zof >= 99)]
                splits += [("cv", fold != k, fold == k) for k in range(args.folds)]
                splits += [("all", np.ones(len(nuc), bool), np.ones(len(nuc), bool))]
                for kind, tr, te in splits:
                    ntr = [n for n, b in zip(nuc, tr) if b]
                    nte = [n for n, b in zip(nuc, te) if b]
                    x, nev = F.fit(ntr, sh, iso, args.maxfev)
                    fits.append(dict(shape=src, iso=iso, split=kind, n_train=len(ntr), evals=nev,
                                     **dict(zip(NAMES + ("f2", "d4"), map(float, x)))))
                    for lab, xx in (("universal", x0), ("refit", x)):
                        for n, st in zip(nte, F.states(nte, sh, iso, xx)):
                            rec.append(dict(shape=src, iso=iso, split=kind, params=lab, Z=n[0], A=n[1],
                                            exp="|".join(sorted(n[2])), tentative=n[3], states=enc(st)))
                    if kind == "all":
                        params[src][iso] = dict(zip(NAMES + ("f2", "d4"), map(float, x)))
                    print(src, iso, kind, f"n_train={len(ntr)} evals={nev}", " ".join(f"{v:.3f}" for v in x), flush=True)
    R = pd.DataFrame(rec)
    R.to_csv(out / "oos.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits.csv", index=False)

    # ---------------------------------------------------------------- T by cross-validation, scores, ensemble
    R["st"] = R.states.map(dec)
    R["opts"] = R.exp.map(lambda s: set(s.split("|")))
    Tcv = {}
    for (src, iso, lab), g in R[R.split == "cv"].groupby(["shape", "iso", "params"]):
        w = np.where(g.tentative, 0.5, 1.0)
        ll = [sum(wi * logp(st, o, T) for wi, st, o in zip(w, g.st, g.opts)) for T in TGRID]
        Tcv[(src, iso, lab)] = float(TGRID[int(np.argmax(ll))])
    R["p"] = [probs(st, Tcv[(s, i, l)]) for st, s, i, l in zip(R.st, R["shape"], R.iso, R.params)]
    rows = []
    for (src, iso, kind, lab), g in R.groupby(["shape", "iso", "split", "params"]):
        rows.append(dict(shape=src, iso=iso, split=kind, params=lab, T=Tcv[(src, iso, lab)],
                         **score_probs(list(g.p), list(g.opts), list(g.tentative))))
    for (iso, kind, lab), g in R.groupby(["iso", "split", "params"]):      # ensemble of the two shape sets
        P = []
        for (Z, A), h in g.groupby(["Z", "A"]):
            if len(h) != len(SHAPES):
                continue
            keys = set().union(*h.p)
            P.append(({j: float(np.mean([p.get(j, 0.0) for p in h.p])) for j in keys}, h.opts.iloc[0], h.tentative.iloc[0]))
        rows.append(dict(shape="ensemble", iso=iso, split=kind, params=lab, T=np.nan,
                         **score_probs([a for a, _, _ in P], [b for _, b, _ in P], [c for _, _, c in P])))
    sc = pd.DataFrame(rows)
    sc.to_csv(out / "scores.csv", index=False)
    for src in SHAPES:
        for iso in params[src]:
            params[src][iso].update(T_refit=Tcv[(src, iso, "refit")], T_universal=Tcv[(src, iso, "universal")])
    (out / "params.json").write_text(json.dumps(dict(prior=args.prior, params=params), indent=1))
    print(sc.round(3).to_string(index=False))
    if args.shape_fit or set(args.iso.split(",")) != {"p", "n"}:
        return                                     # diagnostic runs: no odd-odd test, no chains

    # ---------------------------------------------------------------- odd-odd test and the chains
    val, chain = [], []
    for src in SHAPES:
        sh, p = D[src], params[src]
        sets = {"universal": (S.UNIVERSAL, X0, X0, "T_universal"),
                "refit": (params_from([p["p"][k] for k in NAMES], [p["n"][k] for k in NAMES]),
                          np.array([p["p"][k] for k in NAMES]), np.array([p["n"][k] for k in NAMES]), "T_refit")}
        for lab, (par, xp, xn, tk) in sets.items():
            Tp, Tn = p["p"][tk], p["n"][tk]
            for Z, A, opts, tent in oo:
                if (Z, A) in sh:
                    st = oo_states(Z, A, sh[(Z, A)], par, args.nmax)
                    val.append(dict(shape=src, params=lab, Z=Z, A=A, exp="|".join(sorted(opts)), tentative=tent,
                                    p=probs(st, math.hypot(Tp, Tn)), opts=opts))
            for ch, nucs in S.CHAINS.items():
                for Z, A in nucs:
                    if (Z, A) not in sh:
                        continue
                    odd = [i for i, n in (("p", Z), ("n", A - Z)) if n % 2]
                    if len(odd) == 1:
                        i = odd[0]
                        st = qp_states((Z, A, sh[(Z, A)], i, tuple(xp if i == "p" else xn), args.nmax_chain))
                        T = Tp if i == "p" else Tn
                    else:
                        st, T = oo_states(Z, A, sh[(Z, A)], par, args.nmax_chain), math.hypot(Tp, Tn)
                    for j, pj in probs(st, T).items():
                        e, _, conf = next(s for s in st if s[1] == j)
                        chain.append(dict(chain=ch, Z=Z, A=A, shape=src, params=lab, jpi=j, prob=pj, E=e, config=conf))
    V = pd.DataFrame(val)
    oo_rows = []
    for (src, lab), g in V.groupby(["shape", "params"]):
        oo_rows.append(dict(shape=src, params=lab, **score_probs(list(g.p), list(g.opts), list(g.tentative))))
    for lab, g in V.groupby("params"):
        P = []
        for (Z, A), h in g.groupby(["Z", "A"]):
            if len(h) == len(SHAPES):
                keys = set().union(*h.p)
                P.append(({j: float(np.mean([q.get(j, 0.0) for q in h.p])) for j in keys}, h.opts.iloc[0]))
        oo_rows.append(dict(shape="ensemble", params=lab, **score_probs([a for a, _ in P], [b for _, b in P], [])))
    O = pd.DataFrame(oo_rows)
    O.to_csv(out / "oddodd.csv", index=False)
    print(O.round(3).to_string(index=False))
    C = pd.DataFrame(chain)
    C.to_csv(out / "chain_states.csv", index=False)
    avg = (C.groupby(["chain", "Z", "A", "params", "jpi"]).prob.sum() / len(SHAPES)).reset_index()
    avg = avg.sort_values(["chain", "A", "params", "prob"], ascending=[True, False, True, False])
    avg.to_csv(out / "chain_probs.csv", index=False)
    print(avg[(avg.prob > 0.05) & (avg.Z == 119)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
