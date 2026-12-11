#!/usr/bin/env python3
"""Download the 3RScan scans that 3DSSG labels, for relation training.

Only what the relation data needs: sequence.zip (RGB-D frames, poses) and
labels.instances.annotated.v2.ply (per-vertex instance ids). Scans in a test room (a room of
main's 60 evaluation scans) are skipped. Order, for diversity first: one scan per room (the
reference scan), then the rescans. Re-running resumes (finished files are kept, *.part restarted);
it stops before free disk space drops below --min_free_gb.

Downloading implies acceptance of the 3RScan Terms of Use
(https://campar.in.tum.de/public_datasets/3RScan/3RScanTOU.pdf).

    python relations/data/download_3rscan.py --out /mnt/.../3rscan [--max_scans N] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from relations.data.prepare_3rscan import MAIN_EVAL, META_3RSCAN, SSG  # noqa: E402

URL = "https://campar.in.tum.de/public_datasets/3RScan/Dataset/{scan}/{file}"
FILES = ["sequence.zip", "labels.instances.annotated.v2.ply"]


def order() -> list[str]:
    meta = json.load(open(META_3RSCAN))
    room = {}
    for r in meta:
        room[r["reference"]] = r["reference"]
        for s in r["scans"]:
            room[s["reference"]] = r["reference"]
    labelled = {s["scan"] for s in json.load(open(SSG / "relationships.json"))["scans"]}
    test_rooms = {room[p.name] for p in MAIN_EVAL.iterdir() if (p / "meta.json").exists() and p.name in room}
    refs, rescans = [], []
    for r in meta:
        if r["reference"] in test_rooms:
            continue
        refs += [r["reference"]] if r["reference"] in labelled else []
        rescans += [s["reference"] for s in r["scans"] if s["reference"] in labelled]
    return refs + rescans


def fetch(url: str, out: Path) -> int:
    if out.exists() and out.stat().st_size > 0:
        return 0
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            part.rename(out)
            return out.stat().st_size
        except Exception as e:            # network hiccup: retry, then give up on this file
            if attempt == 3:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max_scans", type=int, default=0, help="0: every labelled scan outside the test rooms")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min_free_gb", type=float, default=100.0)
    args = ap.parse_args()
    scans = order()
    scans = scans[:args.max_scans] if args.max_scans else scans
    print(f"{len(scans)} scans to fetch into {args.out}", flush=True)

    def one(scan: str) -> str:
        if shutil.disk_usage(args.out).free / 1e9 < args.min_free_gb:
            return f"{scan}: skipped (disk floor)"
        d = args.out / scan
        d.mkdir(parents=True, exist_ok=True)
        try:
            n = sum(fetch(URL.format(scan=scan, file=f), d / f) for f in FILES)
            return f"{scan}: {n / 1e6:.0f} MB"
        except Exception as e:
            return f"{scan}: FAILED {e}"

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(one, scans)):
            print(f"[{i + 1}/{len(scans)}] {msg} | {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
