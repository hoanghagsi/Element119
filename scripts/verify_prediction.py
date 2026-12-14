#!/usr/bin/env python3
"""Verify the frozen prediction of paper/prereg_50Ti249Bk.

Usage:  python scripts/verify_prediction.py [--full] [--keep DIR]

Default (about 1 min): checks the SHA-256 of the two prediction files and regenerates the paper inputs from the stored
results with `python -m shesim.prereg`; every generated file must equal the committed one (values.tex up to its
date line).
--full (about 1 min more): also recomputes the posterior predictive of all reactions from the stored posterior
samples with `python -m shesim.predict` and compares it with results/calib/pcnprior_v2/predictions*.csv.
Run scripts/unpack_results.py first.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper" / "prereg_50Ti249Bk"
CAL = REPO / "results" / "calib" / "pcnprior_v2"
GENERATED = ["prediction_50Ti249Bk_target.csv", "prediction_50Ti249Bk_thin.csv", "SHA256SUMS", "tab_optimum.tex",
             "tab_thin.tex", "tab_chain.tex", "tab_robust.tex"]


def run(module: str, *args: str) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), MPLBACKEND="Agg")
    print(f"$ python -m shesim.{module} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", f"shesim.{module}", *args], cwd=REPO, env=env, check=True,
                   stdout=subprocess.DEVNULL)


def same(a: Path, b: Path, skip_prefix: str | None = None) -> bool:
    if skip_prefix is None:
        return a.read_bytes() == b.read_bytes()
    keep = lambda p: [ln for ln in p.read_text().splitlines() if not ln.startswith(skip_prefix)]  # noqa: E731
    return keep(a) == keep(b)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--keep", type=Path, default=None, help="write the regenerated files here instead of a temp dir")
    args = ap.parse_args()
    fails = 0
    for line in (PAPER / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        ok = hashlib.sha256((PAPER / name).read_bytes()).hexdigest() == digest
        print(f"{'OK  ' if ok else 'FAIL'} sha256 {name}")
        fails += not ok
    with tempfile.TemporaryDirectory() as tmp:
        out = args.keep or Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        run("prereg", "--out", str(out / "prereg"))
        for f in GENERATED:
            ok = same(out / "prereg" / f, PAPER / f)
            print(f"{'OK  ' if ok else 'FAIL'} regenerated {f}")
            fails += not ok
        ok = same(out / "prereg" / "values.tex", PAPER / "values.tex", skip_prefix="\\newcommand{\\Date}")
        print(f"{'OK  ' if ok else 'FAIL'} regenerated values.tex (date line ignored)")
        fails += not ok
        if args.full:
            run("predict", "--variant", "pcnprior_v2", "--out", str(out / "predict"))
            for f in ("predictions.csv", "predictions_thin.csv", "ranking.csv"):
                ok = same(out / "predict" / f, CAL / f)
                print(f"{'OK  ' if ok else 'FAIL'} recomputed {f}")
                fails += not ok
    print("verification", "PASSED" if fails == 0 else f"FAILED ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
