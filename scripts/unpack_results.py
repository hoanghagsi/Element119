#!/usr/bin/env python3
"""Decompress the stored results (results/**/*.xz) and check every file against results/MANIFEST.sha256.

Usage:  python scripts/unpack_results.py [--check-only]

The decompressed files are written next to the .xz files and are ignored by git. Run once after cloning; the
script is idempotent and exits with status 1 if any file is missing or does not match its checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import lzma
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "results" / "MANIFEST.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="verify without decompressing")
    args = ap.parse_args()
    bad = 0
    entries = [ln.split(None, 1) for ln in MANIFEST.read_text().splitlines() if ln.strip()]
    for digest, rel in entries:
        f = REPO / rel
        xz = f.with_name(f.name + ".xz")
        if not args.check_only and xz.exists() and (not f.exists() or sha256(f) != digest):
            with lzma.open(xz, "rb") as fi, open(f, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        if not f.exists():
            print(f"MISSING  {rel}")
            bad += 1
        elif sha256(f) != digest:
            print(f"MISMATCH {rel}")
            bad += 1
    print(f"{len(entries) - bad}/{len(entries)} result files OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
