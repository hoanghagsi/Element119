"""Shared fixtures: the package path, decompressed stored results and markers for slow / external-data tests."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PAPER = REPO / "paper" / "prereg_50Ti249Bk"
EXTERNAL = {
    "nubase": REPO / "data" / "ame2020" / "nubase_4.mas20.txt",
    "ws4": REPO / "data" / "mass_models" / "ws4" / "WS4.txt",
    "frdm2012": REPO / "data" / "mass_models" / "frdm2012" / "src" / "adndt-frdm2012-submit.tex",
    "hfb31": REPO / "data" / "mass_models" / "bruslib" / "hfb31-dat",
    "bskg3": REPO / "data" / "mass_models" / "bruslib" / "bskg03-dat",
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the prediction code (about 1 min); deselect with -m 'not slow'")
    config.addinivalue_line("markers", "external: needs the third-party tables of scripts/fetch_external.py")


def pytest_collection_modifyitems(config, items):
    missing = [k for k, p in EXTERNAL.items() if not p.exists()]
    if missing:
        skip = pytest.mark.skip(reason=f"external data missing ({', '.join(missing)}); run scripts/fetch_external.py")
        for item in items:
            if "external" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def results_unpacked():
    """Decompress results/**/*.xz once per session and check them against results/MANIFEST.sha256."""
    spec = importlib.util.spec_from_file_location("unpack_results", REPO / "scripts" / "unpack_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv, sys.argv = sys.argv, ["unpack_results.py"]
    try:
        assert mod.main() == 0, "stored results do not match results/MANIFEST.sha256"
    finally:
        sys.argv = argv
    return REPO / "results"
