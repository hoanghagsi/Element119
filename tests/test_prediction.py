"""The frozen prediction: checksums, internal consistency and regeneration from the stored posteriors."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import PAPER, REPO

Q = ["p2p5", "p16", "p50", "p84", "p97p5"]
FILES = ["prediction_50Ti249Bk_target.csv", "prediction_50Ti249Bk_thin.csv"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_checksums():
    sums = dict(reversed(line.split()) for line in (PAPER / "SHA256SUMS").read_text().splitlines())
    assert sorted(sums) == sorted(FILES)
    for f in FILES:
        assert sha256(PAPER / f) == sums[f], f"{f} differs from the frozen prediction"


def test_checksums_quoted_in_paper():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8") + (PAPER / "values.tex").read_text(encoding="utf-8")
    flat = "".join(tex.split()).replace("\\allowbreak", "").replace("{}", "")
    for f in FILES:
        assert sha256(PAPER / f) in flat or sha256(PAPER / f)[:32] in flat, f"SHA-256 of {f} not quoted"


@pytest.mark.parametrize("name", FILES)
def test_quantiles_ordered(name):
    d = pd.read_csv(PAPER / name, comment="#")
    v = d[Q].to_numpy()
    assert (v >= 0).all() and np.isfinite(v).all()
    assert (np.diff(v, axis=1) >= -1e-12).all(), "quantiles must be non-decreasing"
    assert set(d.models) == {"all", "WE", "HF"}
    assert ((d.P_gt_10fb >= 0) & (d.P_gt_10fb <= 1)).all()


def test_channel_sum_dominates():
    d = pd.read_csv(PAPER / FILES[0], comment="#", dtype={"xn": str})
    d = d[d.models == "all"]
    piv = d.pivot_table(index="Estar_mid", columns="xn", values="p50")
    assert (piv["sum"] + 1e-9 >= piv.drop(columns="sum").max(axis=1)).all()


def _run(module, *args, timeout=1800):
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), MPLBACKEND="Agg", OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", f"shesim.{module}", *args], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


@pytest.mark.slow
def test_prereg_regenerates_paper_inputs(results_unpacked, tmp_path):
    """python -m shesim.prereg rebuilds values.tex, the tables and the frozen CSVs bit for bit (except the date)."""
    _run("prereg", "--out", str(tmp_path))
    for f in FILES + ["SHA256SUMS", "tab_optimum.tex", "tab_thin.tex", "tab_chain.tex", "tab_robust.tex"]:
        assert (tmp_path / f).read_bytes() == (PAPER / f).read_bytes(), f
    new = [ln for ln in (tmp_path / "values.tex").read_text().splitlines() if not ln.startswith("\\newcommand{\\Date}")]
    old = [ln for ln in (PAPER / "values.tex").read_text().splitlines() if not ln.startswith("\\newcommand{\\Date}")]
    assert new == old


@pytest.mark.slow
def test_predict_reproduces_production(results_unpacked, tmp_path):
    """The posterior predictive for 50Ti+249Bk, recomputed from the stored posteriors, equals the stored one."""
    _run("predict", "--variant", "pcnprior_v2", "--reactions", "50Ti+249Bk", "--thin", "", "--out", str(tmp_path))
    a = pd.read_csv(tmp_path / "predictions.csv", dtype={"xn": str})
    b = pd.read_csv(results_unpacked / "calib" / "pcnprior_v2" / "predictions.csv", dtype={"xn": str})
    b = b[b.reaction == "50Ti+249Bk"].reset_index(drop=True)
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    num = a.select_dtypes("number").columns
    np.testing.assert_allclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=1e-12, atol=0)
    obj = [c for c in a.columns if c not in num]
    assert (a[obj].astype(str).to_numpy() == b[obj].astype(str).to_numpy()).all()
