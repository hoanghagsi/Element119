#!/usr/bin/env python3
"""Download the third-party inputs listed in data/external/SOURCES.tsv and check their SHA-256.

Usage:  python scripts/fetch_external.py [--only PATTERN] [--force] [--check-only]

These files are not redistributed with this repository (licences of the AME/NUBASE, WS4, BRUSLIB, FRDM2012 and
CCFULL distributions). They are needed only to rerun the physics stages (Tier 3 in docs/REPRODUCIBILITY.md) and the
J^π calculation; the stored results in results/ reproduce the paper without them.

A checksum mismatch is reported and the file is kept under <name>.mismatch: a provider may have revised a table, in
which case the stored results correspond to the version recorded in SOURCES.tsv.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "data" / "external" / "SOURCES.tsv"
AGENT = "Element119-reproducibility/1.0 (+python urllib)"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def extract(blob: bytes, spec: str) -> None:
    """spec 'member>dest[:sha256]' extracts one member; '*>dir' extracts the whole archive into dir."""
    src, dst = spec.split(">", 1)
    dst, _, digest = dst.partition(":")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        if src == "*":
            out = REPO / dst
            out.mkdir(parents=True, exist_ok=True)
            tf.extractall(out, filter="data")
            print(f"  extracted -> {dst}")
            return
        data = tf.extractfile(src).read()
    if digest and sha256(data) != digest:
        print(f"  MISMATCH extracted {src}")
    (REPO / dst).parent.mkdir(parents=True, exist_ok=True)
    (REPO / dst).write_bytes(data)
    print(f"  extracted {src} -> {dst}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="*", help="glob on the target path, e.g. 'data/ame2020/*'")
    ap.add_argument("--force", action="store_true", help="download again even if a valid copy exists")
    ap.add_argument("--check-only", action="store_true", help="check existing files, download nothing")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(TABLE, encoding="utf-8"), delimiter="\t")
            if fnmatch.fnmatch(r["path"], args.only)]
    bad = 0
    for r in rows:
        dest = REPO / r["path"]
        if dest.exists() and not args.force:
            ok = sha256(dest.read_bytes()) == r["sha256"]
            print(f"{'OK      ' if ok else 'MISMATCH'} {r['path']}")
            bad += not ok
            if ok and r["extract"] and not args.check_only:
                extract(dest.read_bytes(), r["extract"])
            continue
        if args.check_only:
            print(f"MISSING  {r['path']}")
            bad += 1
            continue
        try:
            blob = download(r["url"])
        except Exception as exc:                                    # network errors are reported, not fatal
            print(f"FAILED   {r['path']}: {exc}")
            bad += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if sha256(blob) != r["sha256"]:
            dest.with_name(dest.name + ".mismatch").write_bytes(blob)
            print(f"MISMATCH {r['path']} (saved as {dest.name}.mismatch)")
            bad += 1
            continue
        dest.write_bytes(blob)
        print(f"FETCHED  {r['path']} ({len(blob)} bytes)")
        if r["extract"]:
            extract(blob, r["extract"])
    print(f"{len(rows) - bad}/{len(rows)} external files OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
