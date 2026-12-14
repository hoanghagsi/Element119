"""Readers for the mass, fission-barrier and NUBASE tables.

All masses are returned as MASS EXCESS (MeV), keyed by (Z, A).
The load_* functions return a pandas.DataFrame with columns Z, A, N and the data columns.
`mass_tables()` collects all models in a dict {name: Series[(Z,A)] -> ΔM (MeV)}.

Sources (URLs and SHA-256 in data/external/SOURCES.tsv; fetch with scripts/fetch_external.py):
  AME2020 / NUBASE2020 : Wang et al., CPC 45 030003 (2021); Kondev et al., CPC 45 030001 (2021)
  WS4, WS4+RBF, BFWS4  : Wang, Liu, Wu, Meng PLB 734 215 (2014); Wang & Liu CPC 48 094103 (2024)
  HFB-24, HFB-31       : Goriely, Chamel, Pearson PRC 88 024308 (2013); PRC 93 034337 (2016)
  BSkG3 (+barriers)    : Grams et al., EPJA 59 270 (2023)
  FRDM2012             : Möller et al., ADNDT 109-110 1 (2016) (table extracted from the TeX source of arXiv:1508.06294)
  FRDM1995 / KTUY05    : tables distributed with KEWPIE2 (MollerNix.dat, Koura.dat, MollerFisBar.dat, KouraFisBar.dat)
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
KEWPIE_IN = ROOT / "tools" / "kewpie2" / "src" / "final_kewpie2" / "Input"

AMU_MEV = 931.49410242          # 1 u in MeV (CODATA 2018)
ME_N = 8.0713181                # mass excess neutron (MeV)
ME_P = 7.2889711                # atomic mass excess of 1H (MeV)
ME_ALPHA = 2.4249158            # atomic mass excess of 4He (MeV)

ELEMENTS = ("n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
            "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho "
            "Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm "
            "Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()


# Reactions carried through the physics chain (CCFULL → KEWPIE2 → calibration):
# every reaction of data/exp_xs/she_xs.csv (measured σ or upper limit) plus the candidates for Z = 119/120.
PHYS_REACTIONS = [
    "48Ca+237Np", "48Ca+238U", "48Ca+239Pu", "48Ca+240Pu", "48Ca+242Pu", "48Ca+244Pu", "48Ca+243Am", "48Ca+245Cm",
    "48Ca+248Cm", "48Ca+249Bk", "48Ca+249Cf", "48Ca+251Cf", "48Ca+254Es",
    "50Ti+242Pu", "50Ti+244Pu", "50Ti+248Cm", "50Ti+249Bk", "50Ti+249Cf", "50Ti+251Cf",
    "51V+248Cm", "51V+249Bk", "54Cr+238U", "54Cr+243Am", "54Cr+248Cm", "55Mn+243Am", "58Fe+244Pu", "64Ni+238U",
]
CANDIDATES = ["50Ti+249Bk", "50Ti+249Cf", "50Ti+251Cf", "51V+248Cm", "51V+249Bk", "54Cr+243Am", "54Cr+248Cm",
              "55Mn+243Am", "58Fe+244Pu", "48Ca+251Cf"]


def symbol(Z: int) -> str:
    if Z < len(ELEMENTS):
        return ELEMENTS[Z]
    return {119: "119", 120: "120", 121: "121", 122: "122"}.get(Z, str(Z))


def z_of(sym: str) -> int:
    return ELEMENTS.index(sym)


def parse_nuclide(s: str) -> tuple[int, int]:
    """'50Ti' -> (22, 50); '249Cf' -> (98, 249)."""
    m = re.fullmatch(r"(\d+)([A-Za-z]+)", s.strip())
    if not m:
        raise ValueError(s)
    return z_of(m.group(2)), int(m.group(1))


def _num(tok: str) -> float:
    tok = tok.strip()
    if not tok or tok in {"*", "-"}:
        return np.nan
    return float(tok.replace("#", "."))


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df["Z"] = df["Z"].astype(int)
    df["A"] = df["A"].astype(int)
    df["N"] = df["A"] - df["Z"]
    return df.drop_duplicates(["Z", "A"]).set_index(["Z", "A"], drop=False).sort_index()


def _int_rows(path: Path, comment: str = "#"):
    """Yield the tokenised data lines whose first two tokens are integers."""
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            if line.startswith(comment) or line.startswith("//"):
                continue
            tok = line.split()
            if len(tok) >= 3 and re.fullmatch(r"-?\d+", tok[0]) and re.fullmatch(r"-?\d+", tok[1]):
                yield tok


# ----------------------------------------------------------------------------- AME2020 / NUBASE2020
@lru_cache
def load_ame() -> pd.DataFrame:
    """AME2020 mass_1.mas20: ΔM (MeV), uncertainty, flag 'est' (# = extrapolated from systematics)."""
    rows = []
    with open(DATA / "ame2020" / "mass_1.mas20.txt", encoding="latin-1") as fh:
        for i, line in enumerate(fh):
            if i < 36 or len(line) < 60:
                continue
            try:
                N, Z, A = int(line[4:9]), int(line[9:14]), int(line[14:19])
            except ValueError:
                continue
            me, dme = line[28:42], line[42:54]
            rows.append(dict(Z=Z, A=A, el=line[20:23].strip(), dM=_num(me) / 1e3, ddM=_num(dme) / 1e3,
                             est="#" in me))
    return _finish(pd.DataFrame(rows))


@lru_cache
def load_nubase() -> pd.DataFrame:
    """NUBASE2020 (ground states only): T1/2 (s), discovery year, decay modes."""
    units = {"ys": 1e-24, "zs": 1e-21, "as": 1e-18, "fs": 1e-15, "ps": 1e-12, "ns": 1e-9, "us": 1e-6,
             "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "y": 3.15576e7, "ky": 3.15576e10,
             "My": 3.15576e13, "Gy": 3.15576e16, "Ty": 3.15576e19, "Py": 3.15576e22, "Ey": 3.15576e25,
             "Zy": 3.15576e28, "Yy": 3.15576e31}
    rows = []
    with open(DATA / "ame2020" / "nubase_4.mas20.txt", encoding="latin-1") as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 40:
                continue
            if line[7] != "0":          # ground states only
                continue
            A, Z = int(line[0:3]), int(line[4:7])
            thalf = line[69:78].strip()
            unit = line[78:80].strip()
            t = np.inf if thalf.startswith("stbl") else np.nan
            if thalf and not thalf.startswith(("stbl", "p-unst")):
                try:
                    t = float(thalf.replace("#", "").replace("<", "").replace(">", "").replace("~", "")) \
                        * units.get(unit, np.nan)
                except ValueError:
                    t = np.nan
            year = line[114:118].strip()
            orig = line[65:67].strip()
            rows.append(dict(Z=Z, A=A, T12_s=t, T12_est="#" in thalf, year=int(year) if year.isdigit() else None,
                             flag=orig, decay=line[119:].strip()))
    return _finish(pd.DataFrame(rows))


# SHE isotopes discovered AFTER NUBASE2020 (added by hand, with references)
POST_NUBASE_DISCOVERIES = {
    (115, 286): "Oganessian+ PRC 106 064306 (2022)",
    (103, 264): "Oganessian+ PRC 106 L031301 (2022)",
    (110, 276): "Oganessian+ PRC 108 024611 (2023)",
    (110, 275): "Oganessian+ PRC 109 054307 (2024)",
    (108, 272): "Oganessian+ PRC 108 024611 (2023)",
    (106, 268): "Oganessian+ PRC 108 024611 (2023)",
    (116, 288): "Oganessian+ PRC 112 014603 (2025)",
    (116, 289): "Oganessian+ PRC 112 014603 (2025)",
    (112, 280): "Oganessian+ PRC 112 014603 (2025)",
}


# Listed in NUBASE2020 but based on one unconfirmed chain -> treated as NOT known
TENTATIVE = {
    (118, 295): "listed in NUBASE2020 (one unconfirmed chain); Brewer+ PRC 98 024317 (2018) treat 295Og as a new target",
}


def is_known(Z: int, A: int) -> bool:
    nb = load_nubase()
    if (Z, A) in POST_NUBASE_DISCOVERIES:
        return True
    if (Z, A) in TENTATIVE:
        return False
    if (Z, A) not in nb.index:
        return False
    r = nb.loc[(Z, A)]
    return r["year"] is not None and not pd.isna(r["year"]) and r["flag"] != "RN"


# ----------------------------------------------------------------------------- WS4 family
@lru_cache
def load_ws4() -> pd.DataFrame:
    rows = [dict(Z=int(t[1]), A=int(t[0]), beta2=float(t[2]), Esh=float(t[5]), dM=float(t[10]))
            for t in _int_rows(DATA / "mass_models" / "ws4" / "WS4.txt") if len(t) >= 11]
    return _finish(pd.DataFrame(rows))


@lru_cache
def load_ws4rbf() -> pd.DataFrame:
    rows = [dict(Z=int(t[1]), A=int(t[0]), dM_ws4=float(t[2]), dM=float(t[3]))
            for t in _int_rows(DATA / "mass_models" / "ws4" / "WS4_RBF.txt") if len(t) >= 4]
    return _finish(pd.DataFrame(rows))


@lru_cache
def load_bfws4() -> pd.DataFrame:
    rows = [dict(Z=int(t[1]), A=int(t[0]), Bf=float(t[2]), Bf_DB=float(t[3]))
            for t in _int_rows(DATA / "mass_models" / "ws4" / "BFWS4.txt") if len(t) >= 4]
    return _finish(pd.DataFrame(rows))


# ----------------------------------------------------------------------------- BRUSLIB
@lru_cache
def load_hfb(name: str = "hfb31") -> pd.DataFrame:
    """hfb24 / hfb31 / bskg03: column Mcal = mass excess (MeV)."""
    f = DATA / "mass_models" / "bruslib" / f"{name}-dat"
    rows = []
    for t in _int_rows(f):
        try:
            rows.append(dict(Z=int(t[0]), A=int(t[1]), beta2=float(t[2]), dM=float(t[9])))
        except (ValueError, IndexError):
            continue
    return _finish(pd.DataFrame(rows))


@lru_cache
def load_bskg3_barriers() -> pd.DataFrame:
    """Bf = max(inner, outer1, outer2) (MeV) from barriers_bskg3.dat (Z=70–118)."""
    f = DATA / "mass_models" / "bruslib" / "hfbpath_bskg3" / "barriers_bskg3.dat"
    rows = []
    for t in _int_rows(f):
        Z, A = int(t[0]), int(t[2])
        e_in, e_o1, e_o2 = float(t[3]), float(t[7]), float(t[11])
        rows.append(dict(Z=Z, A=A, B_inner=e_in, B_outer=max(e_o1, e_o2), Bf=max(e_in, e_o1, e_o2)))
    return _finish(pd.DataFrame(rows))


# ----------------------------------------------------------------------------- FRDM2012 (TeX)
@lru_cache
def load_frdm2012() -> pd.DataFrame:
    """FRDM2012 table from the TeX source: β2, E_s+p (shell+pairing), M_th (mass excess, MeV)."""
    f = DATA / "mass_models" / "frdm2012" / "src" / "adndt-frdm2012-submit.tex"
    zpat = re.compile(r"\{\\mib Z\\/\}\s*\{\\bf\s*=\s*(\d+)")
    npat = re.compile(r"^\s*(?:&\s*)?\\hspace\*\{-0\.12in\}\s+(\d+)\s*$")
    vpat = re.compile(r"^\\ha\s*(\S*)\s*\$")
    rows, Z, ints, vals = [], None, [], []
    started = False
    with open(f, encoding="latin-1") as fh:
        for line in fh:
            m = zpat.search(line)
            if m:
                Z, started, ints, vals = int(m.group(1)), True, [], []
                continue
            if not started or Z is None:
                continue
            m = npat.match(line)
            if m:
                ints.append(int(m.group(1)))
                continue
            m = vpat.match(line)
            if m:
                vals.append(m.group(1))
                continue
            if line.startswith("\\\\") and len(ints) >= 2 and len(vals) == 16:
                N, A = ints[-2], ints[-1]
                if N + Z == A:
                    v = [float(x) if x else np.nan for x in vals]
                    rows.append(dict(Z=Z, A=A, beta2=v[4], beta3=v[5], beta4=v[6], beta6=v[7], Esp=v[8], dM=v[11],
                                     dM_exp=v[12]))
                ints, vals = [], []
    return _finish(pd.DataFrame(rows))


# ----------------------------------------------------------------------------- KEWPIE2 tables
@lru_cache
def load_kewpie_table(name: str) -> pd.DataFrame:
    """MollerNix / Koura (MassTab: Z A Mass ESh beta2) or MollerFisBar / KouraFisBar (FissBar: Z A Bf)."""
    sub = "FissBar" if "FisBar" in name else "MassTab"
    f = KEWPIE_IN / sub / f"{name}.dat"
    rows = []
    for t in _int_rows(f, comment="//"):
        if sub == "FissBar":
            rows.append(dict(Z=int(t[0]), A=int(t[1]), Bf=float(t[2])))
        else:
            rows.append(dict(Z=int(t[0]), A=int(t[1]), dM=float(t[2]), Esh=float(t[3]),
                             beta2=float(t[4]) if len(t) > 4 else np.nan))
    return _finish(pd.DataFrame(rows))


# ----------------------------------------------------------------------------- DRHBc (PC-PK1)
@lru_cache
def load_drhbc() -> pd.DataFrame:
    """DRHBc mass table III (PC-PK1, axial deformation + continuum), 8 <= Z <= 120, all parities
    (DRHBc Mass Table Collaboration, arXiv:2610.04886, ancillary Supplementary_material.txt).
    dM = atomic mass excess from Eb_cal (mean-field binding energy WITHOUT the cranking rotational
    correction). The authors recommend Ebrot_cal for absolute masses, but E_rot (~2-2.5 MeV) is switched
    on only for deformed solutions, which puts artificial steps into Q_alpha and shell gaps at shape
    changes (e.g. Q_alpha(294Og) = 14.97 MeV with Ebrot vs 11.87 MeV measured). On the Z >= 100 Q_alpha
    data: rms 0.58 MeV (Eb) vs 0.75 MeV (Ebrot). dM_rot keeps the Ebrot version.
    beta2 = matter quadrupole deformation."""
    f = DATA / "mass_models" / "drhbc" / "DRHBc_III_Supplementary_material.txt"
    rows = []
    with open(f, encoding="latin-1") as fh:
        for line in fh:
            t = line.split()
            if len(t) < 18 or not (t[0].isdigit() and t[1].isdigit() and t[2].isdigit()):
                continue
            N, Z, A = int(t[0]), int(t[1]), int(t[2])
            try:
                B, Brot = float(t[3]), float(t[4])
            except ValueError:
                continue
            rows.append(dict(Z=Z, A=A, dM=Z * ME_P + N * ME_N - B, dM_rot=Z * ME_P + N * ME_N - Brot,
                             beta2=float(t[17]) if t[17] != "####" else np.nan,
                             B_exp=float(t[5]) if t[5] != "####" else np.nan))
    return _finish(pd.DataFrame(rows))


# Skyrme EDF tables of Erler et al., Nature 486, 509 (2012) (HFBTHO, axial, Lipkin-Nogami), as served by
# Mass Explorer / BMEX (github.com/massexplorer/bmex-web, utils/models.h5, read with h5py, numeric blocks
# only) -> data/mass_models/massexplorer/edf_binding_energies.csv. Even-even nuclei are computed; odd-A and
# odd-odd binding energies are Mass Explorer estimates from the even-even values, not blocked calculations.
# The covariant tables in the same file (DD-ME2, DD-MEdelta, DD-PC1, NL3*) stop at N <= 178 for Z >= 106
# and are not used.
EDF_TABLES = ("SkM*", "SkP", "SLy4", "SV-min", "UNEDF0", "UNEDF1")


@lru_cache
def load_edf_table(name: str) -> pd.DataFrame:
    f = DATA / "mass_models" / "massexplorer" / "edf_binding_energies.csv"
    d = pd.read_csv(f)
    d = d[d.model == name].copy()
    d["dM"] = d.Z * ME_P + d.N * ME_N - d.B
    return _finish(d[["Z", "A", "dM", "B"]].reset_index(drop=True))


# ----------------------------------------------------------------------------- combined
MASS_MODELS = ("WS4", "WS4+RBF", "FRDM2012", "FRDM1995", "KTUY05", "HFB-24", "HFB-31", "BSkG3", "DRHBc") + EDF_TABLES
BARRIER_MODELS = ("WS4", "FRDM(KEWPIE2)", "KTUY(KEWPIE2)", "BSkG3")


@lru_cache
def mass_tables() -> dict[str, pd.Series]:
    t = {
        "WS4": load_ws4()["dM"],
        "WS4+RBF": load_ws4rbf()["dM"],
        "FRDM2012": load_frdm2012()["dM"],
        "FRDM1995": load_kewpie_table("MollerNix")["dM"],
        "KTUY05": load_kewpie_table("Koura")["dM"],
        "HFB-24": load_hfb("hfb24")["dM"],
        "HFB-31": load_hfb("hfb31")["dM"],
        "BSkG3": load_hfb("bskg03")["dM"],
    }
    try:                     # tables of the magic-number study only; not needed for the reaction or half-life work
        t["DRHBc"] = load_drhbc()["dM"]
        t |= {k: load_edf_table(k)["dM"] for k in EDF_TABLES}
    except FileNotFoundError:
        pass
    return {k: v.astype(float) for k, v in t.items()}


@lru_cache
def barrier_tables() -> dict[str, pd.Series]:
    return {
        "WS4": load_bfws4()["Bf"],
        "FRDM(KEWPIE2)": load_kewpie_table("MollerFisBar")["Bf"],
        "KTUY(KEWPIE2)": load_kewpie_table("KouraFisBar")["Bf"],
        "BSkG3": load_bskg3_barriers()["Bf"],
    }


def mass_excess(Z: int, A: int, model: str = "AME", allow_est: bool = True) -> float:
    """ΔM (MeV). model='AME' uses AME2020 (including # values if allow_est)."""
    if model == "AME":
        ame = load_ame()
        if (Z, A) in ame.index:
            r = ame.loc[(Z, A)]
            if allow_est or not r["est"]:
                return float(r["dM"])
        return np.nan
    s = mass_tables()[model]
    return float(s.get((Z, A), np.nan))


def best_mass(Z: int, A: int, model: str) -> float:
    """Measured AME value if available, otherwise the model."""
    m = mass_excess(Z, A, "AME", allow_est=False)
    return m if np.isfinite(m) else mass_excess(Z, A, model)


def S_n(Z, A, model):
    return best_mass(Z, A - 1, model) + ME_N - best_mass(Z, A, model)


def Q_alpha(Z, A, model):
    return best_mass(Z, A, model) - best_mass(Z - 2, A - 4, model) - ME_ALPHA


def fission_barrier(Z, A, model):
    return float(barrier_tables()[model].get((Z, A), np.nan))


# ----------------------------------------------------------------------------- α half-life (UDL)
def udl_log10_t_alpha(Z: int, A: int, Qa: float) -> float:
    """Universal Decay Law (Qi et al. PRL 103 072501 (2009); PRC 80 044326):
    log10 T = a Zc Zd sqrt(Ared/Q) + b sqrt(Ared Zc Zd (Ad^1/3 + Ac^1/3)) + c, cho α (Zc=2, Ac=4)."""
    if not np.isfinite(Qa) or Qa <= 0:
        return np.nan
    a, b, c = 0.4314, -0.4087, -25.7725
    Zd, Ad = Z - 2, A - 4
    Ared = 4 * Ad / A
    return a * 2 * Zd * np.sqrt(Ared / Qa) + b * np.sqrt(Ared * 2 * Zd * (Ad ** (1 / 3) + 4 ** (1 / 3))) + c


if __name__ == "__main__":
    for k, s in mass_tables().items():
        print(f"{k:9s} n={len(s):6d}  ΔM(294Og)={s.get((118, 294), np.nan):8.2f}  ΔM(299,120)={s.get((120, 299), np.nan):8.2f}")
    for k, s in barrier_tables().items():
        print(f"Bf {k:14s} n={len(s):6d}  Bf(294Og)={s.get((118, 294), np.nan):6.2f}  Bf(296,120)={s.get((120, 296), np.nan):6.2f}")
    ame = load_ame()
    print("AME rows", len(ame), " 48Ca", mass_excess(20, 48), " 249Cf", mass_excess(98, 249))
    print("NUBASE rows", len(load_nubase()), " known 294Og:", is_known(118, 294), " 295Og:", is_known(118, 295),
          " 289Lv:", is_known(116, 289), " 293Og:", is_known(118, 293))
