"""Integrity of the calibration data, the stored results and the list of external inputs."""
from __future__ import annotations

import csv
import re

import numpy as np
import pandas as pd

from conftest import REPO

XS = REPO / "data" / "exp_xs" / "she_xs.csv"
COLUMNS = ["projectile", "target", "CN", "channel", "product", "E_lab_MeV", "Estar_lo", "Estar_hi", "Estar_mid",
           "n_events", "dose_1e18", "target_mgcm2", "sigma_pb", "err_lo_pb", "err_hi_pb", "upper_limit",
           "preliminary", "facility", "separator", "year", "reference", "doi", "Estar_mass_table", "notes"]


def test_cross_section_table_schema():
    d = pd.read_csv(XS)
    assert list(d.columns) == COLUMNS
    assert not d.duplicated().any()
    assert set(d.upper_limit.unique()) <= {0, 1} and set(d.preliminary.unique()) <= {0, 1}
    info = d.sigma_pb.isna()                                   # event-count records without a cross section
    assert d.notes[info].notna().all(), "records without sigma must say why"
    d = d[~info]
    assert (d.sigma_pb > 0).all()
    m = (d.upper_limit == 0) & d.err_lo_pb.notna()
    assert (d.loc[m, "err_lo_pb"] > 0).all() and (d.loc[m, "err_hi_pb"] > 0).all()
    assert (d.loc[m, "err_lo_pb"] < d.loc[m, "sigma_pb"]).all(), "lower error must keep sigma positive"
    no_err = (d.upper_limit == 0) & d.err_lo_pb.isna()          # combine_xs.measured_points: Poisson from N or 0.3 dex
    assert d.loc[no_err, "notes"].notna().all() or d.loc[no_err, "n_events"].notna().all()


def test_cross_section_table_physics():
    d = pd.read_csv(XS)
    ok = d.Estar_mid.notna()
    assert ((d.Estar_mid[ok] > 20) & (d.Estar_mid[ok] < 70)).all()
    rng = ok & d.Estar_lo.notna() & d.Estar_hi.notna()
    assert (d.Estar_lo[rng] <= d.Estar_mid[rng] + 1e-9).all() and (d.Estar_mid[rng] <= d.Estar_hi[rng] + 1e-9).all()
    no_e = d.Estar_mid.isna() & d.E_lab_MeV.isna()             # not usable in the calibration (skipped there)
    assert ((d.upper_limit == 1) | (d.preliminary == 1) | d.notes.notna())[no_e].all()
    from shesim.nuclear_data import parse_nuclide as pn

    def parse_nuclide(s):                                      # also '299119' = A 299, Z 119 (no symbol yet)
        return (int(s[3:]), int(s[:3])) if s.isdigit() else pn(s)

    for r in d.itertuples():                                   # CN = projectile + target; product = CN - xn
        (zp, ap), (zt, at), (zc, ac) = parse_nuclide(r.projectile), parse_nuclide(r.target), parse_nuclide(r.CN)
        assert (zc, ac) == (zp + zt, ap + at), r.CN
        m = re.fullmatch(r"(\d)n", r.channel)
        if m and isinstance(r.product, str):
            assert parse_nuclide(r.product) == (zc, ac - int(m.group(1))), r.product
    assert d.doi.dropna().str.match(r"^10\.\d{4,9}/").all()


def test_stored_results_checksums(results_unpacked):
    lines = (results_unpacked / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) > 200
    for ln in lines:
        digest, rel = ln.split(None, 1)
        assert re.fullmatch(r"[0-9a-f]{64}", digest) and (REPO / rel).exists()


def test_posteriors_are_finite(results_unpacked):
    ev = pd.read_csv(results_unpacked / "calib" / "pcnprior_v2" / "evidence.csv")
    assert np.isclose(ev.weight.sum(), 1.0, atol=1e-6)
    files = sorted((results_unpacked / "calib" / "pcnprior_v2").glob("posterior_*.npy"))
    assert len(files) == len(ev) == 40
    for f in files:
        p = np.load(f)
        assert p.ndim == 2 and len(p) > 100 and np.isfinite(p).all()


def test_external_sources_table():
    rows = list(csv.DictReader(open(REPO / "data" / "external" / "SOURCES.tsv", encoding="utf-8"), delimiter="\t"))
    assert len(rows) >= 10
    for r in rows:
        assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), r["path"]
        assert r["url"].startswith(("http://", "https://")) and int(r["bytes"]) > 0 and r["reference"]
