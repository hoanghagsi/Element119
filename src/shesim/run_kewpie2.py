"""Survival probability W_sur(E*) of the compound nucleus from KEWPIE2 (Kramers–Strutinsky, Weisskopf/Hauser-Feshbach).

Method: KEWPIE2 is run with its own EBD capture model; because KEWPIE2 sets σ_fus = σ_cap and has NO P_CN,
the ratio σ_xn/σ_fus at each E* is W_sur(xn, E*) (averaged over the EBD J distribution with Hauser-Feshbach).

Consistent (mass table + fission barrier) sets:
  FRDM95+MN    : Möller–Nix (FRDM1995) + Möller et al. barriers
  FRDM95+TF    : Möller–Nix + Thomas-Fermi barriers (Myers–Świątecki) − δW_sh
  KTUY+K       : Koura (KTUY05) + Koura barriers
  WS4+BFWS4    : WS4 (Wang et al. 2014) + BFWS4 barriers (Wang & Liu 2024)

Run:  python -m shesim.run_kewpie2 [--eva WE|HF] [--sens]   (needs a KEWPIE2 build, see docs/REPRODUCIBILITY.md)
Out:  results/physics/kewpie2/<CN>__<set>__<tag>/Results/out.dat  and  results/physics/kewpie2_wsur.csv

Emulator designs:
  --design N        v1 WE design over DESIGN_V1 (tags D..) → kewpie2_wsur_design.csv
  --design2 N       v2 WE design over the wider DESIGN (tags W..) → kewpie2_wsur_design2.csv
  --design3 N       v3 WE design over DESIGN_V3 (sensitivity box, tags X..) → kewpie2_wsur_design3.csv
  --hf-design N     HF design over HF_DESIGN (adds the moment-of-inertia factor), fast HF per E* point
                    (tags H<i>_E<E*>_k<step>) plus WE at the same point (H<i>_WE) → kewpie2_wsur_hfdesign.csv
  --collect design2|design3|hfdesign   re-assemble a CSV from the run directories (also while a run is going)
  Design runs are resumable: a run directory that already holds a finished run of the same input is reused.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import nuclear_data as nd

KDIR = nd.ROOT / "tools" / "kewpie2" / "build" / "final_kewpie2"
EXE = KDIR / "Executable" / "KEWPIE2.exe"
TAB = nd.ROOT / "data" / "kewpie_tables"
OUT = nd.ROOT / "results" / "physics" / "kewpie2"

SETS = {
    "FRDM95+MN": dict(mass=0, masstab="Koura.dat", fisbar=0, fbtab="MollerFisBar.dat"),
    # TF barrier: KEWPIE2 option fisbar=1 (Myers–Świątecki TF − E_sh) written out as a table (TF_MN.dat, see
    # tf_table) so that the barrier can be shifted like the other sets; identical W_sur at ΔB = 0.
    "FRDM95+TF": dict(mass=0, masstab="Koura.dat", fisbar=0, fbtab="TF_MN.dat"),
    "KTUY+K": dict(mass=1, masstab="Koura.dat", fisbar=0, fbtab="KouraFisBar.dat"),
    "WS4+BFWS4": dict(mass=1, masstab="WS4.dat", fisbar=0, fbtab="BFWS4.dat"),
}

BASE = dict(shell=1, shellfac=1.0, kinstep=0.1, ld=1, Ed=19.0, afan=1.0, inertia=0.4, pairing=1, kramers=1,
            coll=1, beta=5e21, wgs=1.0, wsd=1.0, eva=1, optical=0, hw=0, emin=25.0, emax=56.0, estep=0.1,
            eplot=1.0, jmin=0, jmax=80, nn=6, npr=0, types=1, gamma=1, gsf=1, ftime=0, tfac=1.1, ttrans=0.0,
            tcut=1e-6, wcut=1e-50, fusion=1, b0=0.0, bvar=0.0, ngl=32)


def write_table(path, text: str) -> None:
    """Write a table that running KEWPIE2 processes may be reading: only when the content changes, and atomically
    (temporary file + rename), so that a run starting at the same moment never reads a half-written file."""
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def build_tables():
    """Copy the KEWPIE2 tables and write WS4.dat and BFWS4.dat in the same format."""
    for sub in ("MassTab", "FissBar", "Fusion"):
        (TAB / sub).mkdir(parents=True, exist_ok=True)
        for f in (KDIR / "Input" / sub).iterdir():
            dst = TAB / sub / f.name
            if not dst.exists():
                dst.write_bytes(f.read_bytes())
    ws = nd.load_ws4().reset_index(drop=True)
    light = pd.read_csv(TAB / "MassTab" / "Koura.dat", sep=r"\s+", comment="/", header=None,
                        names=["Z", "A", "M", "Esh", "b2"])
    have = set(zip(ws.Z, ws.A))
    # Light particles (n, p, α, …) missing from WS4 are taken from the Koura table so that KEWPIE2 has the emission Q values.
    txt = ["// Z A Mass ESh beta2\n"]
    txt += [f"{r.Z}\t{r.A}\t{r.M}\t{r.Esh}\t{r.b2}\n" for r in light.itertuples() if (r.Z, r.A) not in have and r.A < 16]
    txt += [f"{r.Z}\t{r.A}\t{r.dM:.4f}\t{r.Esh:.4f}\t{r.beta2:.4f}\n" for r in ws.sort_values(["Z", "A"]).itertuples()]
    write_table(TAB / "MassTab" / "WS4.dat", "".join(txt))
    # Fill holes in the barrier tables: linear interpolation in A at fixed Z; at the neutron-rich edge, constant extension
    # by at most two isotopes (e.g. MollerFisBar stops at 296Ts and lacks the 297Ts compound nucleus of 48Ca+249Bk).
    # KEWPIE2 treats a missing node as B_f = 0, which gives a spurious W_sur = 0.
    for name in ("MollerFisBar.dat", "KouraFisBar.dat"):
        src = KDIR / "Input" / "FissBar" / name
        t = pd.read_csv(src, sep=r"\s+", comment="/", header=None, names=["Z", "A", "Bf"])
        filled = []
        for Z, g in t.groupby("Z"):
            g = g.set_index("A").Bf
            g = g[~g.index.duplicated(keep="last")]          # KEWPIE2 keeps the last value read
            full = g.reindex(range(g.index.min(), g.index.max() + 3))   # +2: constant extension by at most two isotopes
            miss = full[full.isna()].index.tolist()
            full = full.interpolate()
            filled += [(Z, a) for a in miss]
            t = pd.concat([t[t.Z != Z], pd.DataFrame({"Z": Z, "A": full.index, "Bf": full.values})])
        t = t.sort_values(["Z", "A"])
        write_table(TAB / "FissBar" / name, "// Z A Bf\n" + "".join(f"{r.Z}\t{r.A}\t{r.Bf:.4g}\n" for r in t.itertuples()))
        write_table(TAB / "FissBar" / f"{name}.filled.txt",
                    "Nodes interpolated in A (fixed Z):\n" + "\n".join(f"{z} {a}" for z, a in filled) + "\n")
    bf = nd.load_bfws4().reset_index(drop=True)
    write_table(TAB / "FissBar" / "BFWS4.dat",
                "// Z A Bf\n" + "".join(f"{r.Z}\t{r.A}\t{r.Bf:.3f}\n" for r in bf.sort_values(["Z", "A"]).itertuples()))
    tf_table()


def tf_barrier(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Port of KEWPIE2 Element::FisBar1: Thomas-Fermi barrier, Myers & Świątecki PRC 60 (1999) 014606."""
    A, Z = np.asarray(A, float), np.asarray(Z, float)
    X0, X1 = 48.5428, 34.15
    I = (A - 2 * Z) / A
    k = 1.9 + (Z - 80.0) / 75.0
    S = np.cbrt(A * A) * (1 - k * I * I)
    X = Z * Z / (A * (1 - k * I * I))
    F = np.where((X >= 30) & (X <= X1), 0.595553 - 0.124136 * (X - X1),
                 np.where((X > X1) & (X <= X0), 0.000199749 * (X0 - X) ** 3, 0.0))
    return np.clip(F * S, 0.0, None)


def tf_table():
    """B_f = TF − E_sh(Möller–Nix), as KEWPIE2 computes it for fisbar=1 with shell factor 1."""
    mn = pd.read_csv(TAB / "MassTab" / "MollerNix.dat", sep=r"\s+", comment="/", header=None,
                     usecols=[0, 1, 2, 3], names=["Z", "A", "M", "Esh"])
    mn = mn[(mn.Z >= 70) & (mn.A > 1)]
    bf = tf_barrier(mn.A.values, mn.Z.values) - mn.Esh.values
    # KEWPIE2 skips tokens up to "Bf": nothing may follow it on the header line
    write_table(TAB / "FissBar" / "TF_MN.dat",
                "// Z A Bf\n" + "".join(f"{z}\t{a}\t{b:.4f}\n" for z, a, b in zip(mn.Z, mn.A, bf)))


def shifted_tables(dBs) -> None:
    """Copies of every barrier table with B_f + ΔB (MeV), clipped at 0, in FissBar_dB/<ΔB>/ (one per design ΔB)."""
    for dB in sorted(set(round(float(x), 3) for x in dBs)):
        d = TAB / "FissBar_dB" / f"{dB:+.3f}"
        d.mkdir(parents=True, exist_ok=True)
        for f in (TAB / "FissBar").glob("*.dat"):
            t = pd.read_csv(f, sep=r"\s+", comment="/", header=None, usecols=[0, 1, 2], names=["Z", "A", "Bf"])
            t["Bf"] = np.clip(t.Bf + dB, 0.0, None)
            write_table(d / f.name, "// Z A Bf\n" + t.to_csv(sep="\t", index=False, header=False, float_format="%.4f"))


def design_points(n: int, seed: int = 7, box: dict | None = None, prefix: str = "D") -> pd.DataFrame:
    """Latin hypercube over the parameters of box (default DESIGN: ΔB_f, E_d, a_f/a_n) for the emulators."""
    from scipy.stats import qmc
    box = box or DESIGN
    keys = list(box)
    lo, hi = np.array([box[k][0] for k in keys]), np.array([box[k][1] for k in keys])
    u = qmc.LatinHypercube(d=len(keys), seed=seed, optimization="random-cd").random(n)
    d = pd.DataFrame(qmc.scale(u, lo, hi), columns=keys).round({"dB": 3, "Ed": 2, "afan": 4, "inertia": 3})
    d.insert(0, "design", [f"{prefix}{i:02d}" for i in range(n)])
    return d


# Emulator box. v1: ΔB_f ∈ [−3, 2], E_d ∈ [14, 26], a_f/a_n ∈ [0.97, 1.08]; the posterior sat at the
# E_d and a_f/a_n edges, so v2 widens it (training set = v1 design D.., v2 design W.., reference run).
DESIGN_V1 = {"dB": (-3.0, 2.0), "Ed": (14.0, 26.0), "afan": (0.97, 1.08)}   # MeV, MeV, —
DESIGN = {"dB": (-4.0, 2.0), "Ed": (8.0, 26.0), "afan": (0.97, 1.20)}
# sensitivity box: in v2 the pcnZ posterior piles up at a_f/a_n = 1.20 and E_d near 26 MeV
DESIGN_V3 = {"dB": (-4.0, 3.0), "Ed": (8.0, 35.0), "afan": (0.97, 1.35)}
# Hauser–Feshbach design: the same three parameters plus KEWPIE2's moment-of-inertia factor (0.4 = default,
# 1 = rigid sphere); a test on ⁴⁸Ca+²⁴³Am found 1.0 better than 0.4, so the range extends past rigid.
HF_DESIGN = dict(DESIGN, inertia=(0.4, 1.3))
HF_STEPS = (0.5, 1.0)                                # fast HF: Richardson extrapolation of these two steps


def hf_estar(rx: str) -> np.ndarray:
    """E* grid of the HF design: 26–51 MeV covers every measured point; candidates up to 55 MeV (5n optima)."""
    return np.arange(26.0, (55.0 if rx in nd.CANDIDATES else 51.0) + 0.5)


def input_text(Zp, Ap, Zt, At, s: dict, p: dict, outname: str) -> str:
    """Keep the comments of the original input.inp: Readinput.cpp identifies each line by the last word of its comment."""
    vals = [Zp, Ap, Zt, At, p["shell"], p["shellfac"], p["kinstep"], p["ld"], p["Ed"], p["afan"], p["inertia"],
            s["mass"], p["pairing"], p["kramers"], p["coll"], f"{p['beta']:.3g}", p["wgs"], p["wsd"], p["eva"],
            p["optical"], p["hw"], s["fisbar"], p["emin"], p["emax"], p["estep"], p["eplot"], p["jmin"], p["jmax"],
            p["nn"], p["npr"], p["types"], p["gamma"], p["gsf"], p["ftime"], p["tfac"], f"{p['ttrans']:.3g}",
            f"{p['tcut']:.3g}", f"{p['wcut']:.3g}", p["fusion"], f"{p['b0']} {p['bvar']}", p["ngl"],
            "CaPu.dat", s["masstab"], s["fbtab"], outname]
    tpl = [l for l in (KDIR / "Input" / "input.inp").read_text().splitlines() if l.strip()]
    assert len(tpl) == len(vals), (len(tpl), len(vals))
    out = []
    for line, v in zip(tpl, vals):
        i = line.index("//")
        out.append(f"{v}\t\t{line[i:]}")
    return "\n".join(out) + "\n"


def run_one(beam, target, setname, tag="base", resume=False, claim=False, **over):
    """claim=True (with resume): skip the run if another process has already claimed it (atomic mkdir of d/.claim),
    so several processes can share one design subset. Returns None for a run claimed elsewhere."""
    Zp, Ap = nd.parse_nuclide(beam)
    Zt, At = nd.parse_nuclide(target)
    p = dict(BASE, **over)
    s = SETS[setname]
    CN = f"{Ap + At}{nd.ELEMENTS[Zp + Zt] if Zp + Zt < len(nd.ELEMENTS) else Zp + Zt}"
    d = OUT / f"{beam}+{target}__{setname}__{tag}"
    for sub in ("Executable", "Input", "Results"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("MassTab", "FissBar", "Fusion"):
        link = d / "Input" / sub
        src = TAB / sub
        if sub == "FissBar" and p.get("dB", 0.0):
            src = TAB / "FissBar_dB" / f"{round(float(p['dB']), 3):+.3f}"
        if link.is_symlink() and os.readlink(link) != str(src):
            link.unlink()
        if not link.exists():
            os.symlink(src, link)
    exe = d / "Executable" / "KEWPIE2.exe"
    if not exe.exists():
        os.symlink(EXE, exe)
    inp = input_text(Zp, Ap, Zt, At, s, p, "out.dat")
    if resume and finished(d, inp):                   # same input already run to the end: reuse it
        return parse_out(d, f"{beam}+{target}", CN, setname, tag, p["nn"], np.nan, over)
    if claim:
        try:
            os.mkdir(d / ".claim")
        except FileExistsError:
            return None
    (d / "Input" / "input.inp").write_text(inp)
    t0 = time.time()
    with open(d / "stdout.txt", "w") as fo:
        subprocess.run(["./KEWPIE2.exe"], cwd=d / "Executable", stdout=fo, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, check=False)
    dt = time.time() - t0
    return parse_out(d, f"{beam}+{target}", CN, setname, tag, p["nn"], dt, over)


def finished(d, inp=None) -> bool:
    """True if run directory d holds a complete KEWPIE2 run (of input inp, if given)."""
    so, fi = d / "stdout.txt", d / "Input" / "input.inp"
    if not (so.exists() and (d / "Results" / "out.dat").exists() and fi.exists()):
        return False
    if inp is not None and fi.read_text() != inp:
        return False
    return "Computational time" in so.read_text(errors="ignore")


def parse_out(d, reaction, CN, setname, tag, nn, dt, over):
    f = d / "Results" / "out.dat"
    if not f.exists():
        raise RuntimeError(f"KEWPIE2 failed: {d}/stdout.txt")
    hdr = [l for l in f.read_text().splitlines() if l.startswith("# Estar")][0]
    cols = hdr.lstrip("# ").split()
    a = np.loadtxt(f, comments="#", ndmin=2)
    df = pd.DataFrame(a[:, :len(cols)], columns=cols)
    rows = []
    for _, r in df.iterrows():
        for x in range(1, nn + 1):
            c = f"{x}n0p"
            if c in df:
                rows.append(dict(reaction=reaction, CN=CN, set=setname, tag=tag, Estar=r.Estar,
                                 Ecm_kewpie=r.Ecm, sigma_fus_mb=r.Fusion, xn=x, sigma_xn_mb=r[c],
                                 Wsur=r[c] / r.Fusion if r.Fusion > 0 else np.nan, runtime_s=dt,
                                 **{k: v for k, v in over.items()}))
    return pd.DataFrame(rows)


PHYS = nd.ROOT / "results" / "physics"
# design files: (design table, glob of run directories, output CSV)
DESIGN_FILES = {"D": ("kewpie2_design.csv", "*__D[0-9][0-9]", "kewpie2_wsur_design.csv"),
                "W": ("kewpie2_design2.csv", "*__W[0-9][0-9]", "kewpie2_wsur_design2.csv"),
                "X": ("kewpie2_design3.csv", "*__X[0-9][0-9]", "kewpie2_wsur_design3.csv")}


def _parse_dir(d, tag, over):
    rx, st = d.name.split("__")[:2]
    Zp, Ap = nd.parse_nuclide(rx.split("+")[0])
    Zt, At = nd.parse_nuclide(rx.split("+")[1])
    return parse_out(d, rx, f"{Ap + At}{nd.symbol(Zp + Zt)}", st, tag, BASE["nn"], np.nan, over)


def collect_design(prefix="D"):
    """Re-assemble the WE design CSV (v1: D.., v2: W..) from the finished run directories (partial runs skipped)."""
    tab, pat, outname = DESIGN_FILES[prefix]
    des = pd.read_csv(PHYS / tab).set_index("design")
    res = []
    for d in sorted(OUT.glob(pat)):
        tag = d.name.split("__")[2]
        if tag not in des.index or not finished(d):
            continue
        r = des.loc[tag]
        res.append(_parse_dir(d, tag, dict(dB=r.dB, Ed=r.Ed, afan=r.afan)))
    df = pd.concat(res, ignore_index=True)
    fn = PHYS / outname
    df.to_csv(fn, index=False, float_format="%.6g")
    print(f"{df.groupby(['reaction', 'set', 'tag']).ngroups} finished design runs →", fn)


def collect_hfdesign():
    """HF design (tags H<i>_E<E*>_k<step>, plus H<i>_WE at the same parameters) → kewpie2_wsur_hfdesign.csv.

    For every design point the two energy steps are combined by richardson(); a point (reaction, design, E*) enters
    only when both steps have finished, so the file can be assembled while the run is still going."""
    des = pd.read_csv(PHYS / "kewpie2_hfdesign.csv").set_index("design")
    hf, we = [], []
    for d in sorted(OUT.glob("*__H[0-9][0-9]_*")):
        tag = d.name.split("__")[2]
        di = tag.split("_")[0]
        if di not in des.index or not finished(d):
            continue
        r = des.loc[di]
        th = dict(design=di, dB=r.dB, Ed=r.Ed, afan=r.afan, inertia=r.inertia)
        if tag.endswith("_WE"):
            we.append(_parse_dir(d, tag, th))
        else:
            k = float(tag.split("_k")[1])
            hf.append(_parse_dir(d, tag, dict(th, kinstep=k, estep=k)))
    if not hf:
        print("no finished HF design runs")
        return
    hf = pd.concat(hf, ignore_index=True)
    both = hf.groupby(["reaction", "set", "design", "Estar"]).kinstep.transform("nunique") == len(HF_STEPS)
    hf = hf[both]
    out = [richardson(g, *HF_STEPS).assign(design=di) for di, g in hf.groupby("design")]
    out = pd.concat(out, ignore_index=True)
    out["eva"] = "HF"
    we = pd.concat(we, ignore_index=True).assign(eva="WE") if we else pd.DataFrame()
    df = pd.concat([out, we], ignore_index=True)
    fn = PHYS / "kewpie2_wsur_hfdesign.csv"
    df.to_csv(fn, index=False, float_format="%.6g")
    n = out.groupby(["reaction", "set", "design"]).Estar.nunique()
    print(f"HF design: {len(n)} (reaction, set, design) with {n.sum()} E* points; WE runs: "
          f"{we.groupby(['reaction', 'set', 'design']).ngroups if len(we) else 0} →", fn)


def richardson(df, k1, k2, p=2.0, blend=(2.0, 3.5)):
    """W_xn at zero energy step from HF runs at steps k1 < k2 (kinstep = estep), taking the step error ∝ k^p.

    p = 2 fits kewpie2_hf_kinstep_test.csv (48Ca+243Am, E* 36 and 42). A large ratio r = W(k2)/W(k1) means that the
    step error is out of its k^p regime, mostly for a channel near its threshold. The result therefore moves smoothly,
    in log W, from the extrapolation (r ≤ blend[0]) to the k1 run (r ≥ blend[1]), with weight lam. A hard switch would
    leave steps in W(E*) that an emulator cannot fit.
    Checked against the 120 channels within ×100 of the strongest that also have 0.1 MeV runs (48Ca+243Am, 50Ti+249Bk):
    rms 0.045 dex, max 0.20 dex, bias −0.004 dex. k = 0.5 MeV alone gives rms 0.063 dex and a bias of
    +0.032 dex. The blend window was chosen on those same comparisons; other windows give rms 0.044–0.049 dex."""
    key = ["reaction", "CN", "set", "Estar", "xn"]
    a = df[np.isclose(df.kinstep, k1)].set_index(key)
    b = df[np.isclose(df.kinstep, k2)].set_index(key).reindex(a.index)
    w = (k2 ** p * a.Wsur - k1 ** p * b.Wsur) / (k2 ** p - k1 ** p)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = b.Wsur / a.Wsur
        lam = np.clip((blend[1] - ratio) / (blend[1] - blend[0]), 0, 1).where((w > 0) & (ratio > 0), 0).fillna(0)
        val = np.where(lam > 0, a.Wsur * (w / a.Wsur) ** lam, a.Wsur)
    r = a.copy()
    r["Wsur"] = val
    r["sigma_xn_mb"] = r.Wsur * r.sigma_fus_mb
    r["runtime_s"] = a.runtime_s + b.runtime_s
    r["kinstep"] = r["estep"] = 0.0
    r["lam"] = lam.values                       # 1 = Richardson value, 0 = the k1 run
    r = r.reset_index()
    r["tag"] = r.tag.str.replace(f"_k{k1:g}", "_R", regex=False)      # HF_E30_k0.5[_I1] → HF_E30_R[_I1]
    return r


SENS = [  # (tag, overrides) — one parameter changed at a time around the standard set
    ("Ed15", dict(Ed=15.0)), ("Ed25", dict(Ed=25.0)),
    ("beta2e21", dict(beta=2e21)), ("beta10e21", dict(beta=1e22)),
    ("noColl", dict(coll=0)), ("afan1.05", dict(afan=1.05)), ("noKramers", dict(kramers=0)),
    ("HF", dict(eva=0, jmax=60)),
]


def _design_table(n, box, prefix, seed, fname):
    """Design table, written once; a rerun (resume) must ask for the same number of points."""
    fn = PHYS / fname
    if fn.exists():
        des = pd.read_csv(fn)
        if len(des) != n:
            raise SystemExit(f"{fn} has {len(des)} points, not {n}: move it away to start a new design")
        return des
    des = design_points(n, seed=seed, box=box, prefix=prefix)
    des.to_csv(fn, index=False)
    return des


def run_designs(args):
    """v2 WE design and/or HF design. Finished runs with the same input are reused, so the job can be restarted."""
    build_tables()
    rxs, sets = args.reactions.split(","), args.sets.split(",")
    jobs, dbs = [], []
    for n, box, pre, seed in ((args.design2, DESIGN, "W", 11), (args.design3, DESIGN_V3, "X", 17)):
        if not n:
            continue
        des = _design_table(n, box, pre, seed, DESIGN_FILES[pre][0])
        dbs += list(des.dB)
        jobs += [(0.0, rx, s, r.design, dict(dB=r.dB, Ed=r.Ed, afan=r.afan))
                 for rx in rxs for s in sets for r in des.itertuples()]
    erange = None
    if args.hf_erange:                               # for tests only: a short E* grid
        lo, hi = map(float, args.hf_erange.split(":"))
        erange = np.arange(lo, hi + 0.5)
    if args.hf_design:
        des = _design_table(args.hf_design, HF_DESIGN, "H", 13, "kewpie2_hfdesign.csv")
        dbs += list(des.dB)
        lo, hi = map(int, args.hf_subset.split(":")) if args.hf_subset else (0, len(des))
        sgn = 1.0 if args.reverse else -1.0           # --reverse: last design point first
        for i, r in enumerate(des.itertuples()):        # design-major order: points complete one after another
            if not lo <= i < hi:
                continue
            th = dict(dB=r.dB, Ed=r.Ed, afan=r.afan)
            for rx in rxs:
                for s in sets:
                    jobs.append((sgn * 1e3 * i, rx, s, f"{r.design}_WE", th))
                    jobs += [(e / k + sgn * 1e3 * i, rx, s, f"{r.design}_E{e:g}_k{k:g}",
                              dict(th, inertia=r.inertia, eva=0, jmax=60, emin=e, emax=e, kinstep=k, estep=k))
                             for e in (erange if erange is not None else hf_estar(rx)) for k in HF_STEPS]
    shifted_tables(dbs)
    jobs.sort(key=lambda j: -j[0])                    # within a design point: most expensive first
    print(f"{len(jobs)} KEWPIE2 runs, {args.j} at a time", flush=True)
    done = [0]

    def one(j):
        _, rx, s, tag, over = j
        b, t = rx.split("+")
        try:
            run_one(b, t, s, tag, resume=True, claim=args.claim, **over)
        except Exception as e:                       # one failed run must not stop the others
            print(f"FAILED {rx} {s} {tag}: {e}", flush=True)
        done[0] += 1
        if done[0] % 500 == 0:
            print(f"{done[0]} / {len(jobs)} runs at {time.strftime('%H:%M')}", flush=True)

    with ThreadPoolExecutor(args.j) as ex:
        list(ex.map(one, jobs))
    if args.design2:
        collect_design("W")
    if args.design3:
        collect_design("X")
    if args.hf_design:
        collect_hfdesign()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactions", default=",".join(nd.PHYS_REACTIONS))
    ap.add_argument("--design", type=int, default=0,
                    help="N-point Latin hypercube over (ΔB_f, E_d, a_f/a_n) for every reaction and set (emulator "
                         "training runs for shesim.calibrate)")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--sens", action="store_true", help="parameter-sensitivity scan for 50Ti+249Bk")
    ap.add_argument("--hf", action="store_true", help="use Hauser-Feshbach (J-resolved) for all runs")
    ap.add_argument("--hf-points", default="",
                    help="Hauser-Feshbach for --hf-reaction, one KEWPIE2 process per E* point (lo:hi:step, MeV). "
                         "HF costs ~40 min per point at E*≈29 and grows with E*, so the full 25–56 grid in one "
                         "process takes more than a day; per-point runs make the wall time that of the slowest point.")
    ap.add_argument("--hf-reaction", default="50Ti+249Bk",
                    help="reaction for --hf-points (e.g. 48Ca+243Am to test HF against a measured excitation function)")
    ap.add_argument("--hf-inertia", type=float, default=None,
                    help="moment-of-inertia factor for --hf-points (KEWPIE2 'inertia': I = factor × rigid sphere × "
                         "deformation term; default 0.4). Tags get the suffix _I<factor>")
    ap.add_argument("--hf-steps", default="0.1",
                    help="energy steps (kinstep = estep, MeV) for --hf-points. Two steps, e.g. 0.5,1, add a Richardson "
                         "extrapolation to zero step (rows with kinstep 0, tag HF_E<E*>_R), written to "
                         "kewpie2_wsur_hf_fast_<reaction>.csv; it costs ~1/25 of the 0.1 MeV run")
    ap.add_argument("--collect-design", action="store_true", help="only re-assemble the design CSV from run dirs")
    ap.add_argument("--design2", type=int, default=0,
                    help="v2 WE design: N-point Latin hypercube over the wider box DESIGN (tags W00..), resumable")
    ap.add_argument("--design3", type=int, default=0,
                    help="v3 WE design: N-point Latin hypercube over the sensitivity box DESIGN_V3 (tags X00..)")
    ap.add_argument("--hf-design", type=int, default=0,
                    help="HF design: N-point Latin hypercube over HF_DESIGN (ΔB_f, E_d, a_f/a_n, inertia), fast HF "
                         "(steps HF_STEPS, one process per E* of hf_estar) plus a WE run at the same point; resumable")
    ap.add_argument("--hf-erange", default="", help="lo:hi, E* grid of --hf-design (tests only)")
    ap.add_argument("--hf-subset", default="",
                    help="i0:i1, only design points i0 <= i < i1 of --hf-design, so that two processes can share the "
                         "design without running the same directory")
    ap.add_argument("--claim", action="store_true",
                    help="claim each run (atomic mkdir of <run>/.claim) so several processes can share a subset; "
                         "all processes on that subset must use --claim")
    ap.add_argument("--reverse", action="store_true", help="--hf-design: start from the last design point")
    ap.add_argument("--collect", choices=["design2", "design3", "hfdesign"],
                    help="only re-assemble that CSV from run dirs")
    ap.add_argument("-j", type=int, default=8)
    args = ap.parse_args()
    if args.collect_design:
        return collect_design()
    if args.collect:
        if args.collect == "hfdesign":
            return collect_hfdesign()
        return collect_design("W" if args.collect == "design2" else "X")
    if args.design2 or args.design3 or args.hf_design:
        return run_designs(args)
    build_tables()
    over = dict(eva=0) if args.hf else {}
    tag = "HF" if args.hf else "base"
    jobs = [(rx.split("+")[0], rx.split("+")[1], s, tag, over)
            for rx in args.reactions.split(",") for s in args.sets.split(",")]
    if args.sens:
        jobs += [("50Ti", "249Bk", s, t, dict(o, **over) if t != "HF" else o)
                 for s in args.sets.split(",") for t, o in SENS]
    steps = sorted(float(k) for k in args.hf_steps.split(","))
    fast = steps != [BASE["kinstep"]]
    if args.hf_points:
        lo, hi, st = map(float, args.hf_points.split(":"))
        pts = np.arange(lo, hi + st / 2, st)
        b, t = args.hf_reaction.split("+")
        isuf, iover = (f"_I{args.hf_inertia:g}", dict(inertia=args.hf_inertia)) if args.hf_inertia else ("", {})
        jobs = [(b, t, s, (f"HF_E{e:g}_k{k:g}" if fast else f"HF_E{e:g}") + isuf,
                 dict(eva=0, jmax=60, emin=float(e), emax=float(e), **(dict(kinstep=k, estep=k) if fast else {}),
                      **iover))
                for k in steps for e in pts[::-1] for s in args.sets.split(",")]   # slowest (finest, highest E*) first
    if args.design:
        des = design_points(args.design)
        des.to_csv(nd.ROOT / "results" / "physics" / "kewpie2_design.csv", index=False)
        shifted_tables(des.dB)
        jobs = [(rx.split("+")[0], rx.split("+")[1], s, r.design, dict(dB=r.dB, Ed=r.Ed, afan=r.afan))
                for rx in args.reactions.split(",") for s in args.sets.split(",") for r in des.itertuples()]
    def safe(j):
        try:
            return run_one(j[0], j[1], j[2], j[3], **j[4])
        except Exception as e:                       # one failed run must not lose the others
            print(f"FAILED {j[0]}+{j[1]} {j[2]} {j[3]}: {e}", flush=True)
            return pd.DataFrame()

    with ThreadPoolExecutor(args.j) as ex:
        res = list(ex.map(safe, jobs))
    df = pd.concat(res, ignore_index=True)
    if args.hf_points and fast and len(steps) == 2:
        df = pd.concat([df, richardson(df, *steps)], ignore_index=True)
    fn = nd.ROOT / "results" / "physics" / ("kewpie2_wsur_design.csv" if args.design else
                                            f"kewpie2_wsur_hf_fast_{args.hf_reaction}.csv" if args.hf_points and fast
                                            else ("kewpie2_wsur_hf_points.csv" if args.hf_reaction == "50Ti+249Bk" else
                                                  f"kewpie2_wsur_hf_points_{args.hf_reaction}.csv") if args.hf_points
                                            else "kewpie2_wsur_sens.csv" if args.sens else f"kewpie2_wsur_{tag}.csv")
    if args.hf_points and fast and fn.exists():          # add to the E* points of earlier runs instead of replacing
        df = pd.concat([pd.read_csv(fn), df], ignore_index=True).drop_duplicates(["reaction", "set", "tag", "xn"],
                                                                                keep="last")
    df.to_csv(fn, index=False, float_format="%.6g")
    if args.design:
        print(f"{len(jobs)} runs, runtime per run (s):", df.groupby(["reaction", "set", "tag"]).runtime_s.first()
              .describe()[["min", "50%", "max"]].round(1).to_dict(), "\n→", fn)
        return
    pd.set_option("display.width", 220)
    t = df[(df.reaction == "50Ti+249Bk") & (df.Estar.isin([30, 35, 38, 40, 42, 45, 50]))]
    print(t.pivot_table(index=["set", "tag", "Estar"], columns="xn", values="Wsur").map(lambda x: f"{x:.2e}")
          .to_string())
    print("\nrun time (s):", df.groupby(["reaction", "set", "tag"]).runtime_s.first().describe()[["min", "max"]]
          .round(1).to_dict())
    print("→", fn)


if __name__ == "__main__":
    main()
