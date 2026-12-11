#!/usr/bin/env python3
"""Room-disjoint cross-validation folds over the prepared test scans, added to split.json.

Only main's 60 evaluation scans have frames on elgin (the other 3DSSG scans are empty
placeholder downloads), so training and testing both use them: fold k is scored by a model
trained on the other folds, and no room (3RScan reference scan and its rescans) is in two folds.

    python relations/data/folds.py --root DATA [--k 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

META_3RSCAN = Path("/mnt/ravindu/rvk_HDD/Ravindu/datasets/3rscan/meta/3RScan.json")


def folds(scans: list[str], k: int, seed: int = 0) -> list[list[str]]:
    room = {}
    for r in json.load(open(META_3RSCAN)):
        room[r["reference"]] = r["reference"]
        for s in r["scans"]:
            room[s["reference"]] = r["reference"]
    rooms = sorted({room[s] for s in scans})
    np.random.default_rng(seed).shuffle(rooms)
    # greedy: largest rooms first, each to the fold with the fewest scans
    size = {r: sum(room[s] == r for s in scans) for r in rooms}
    out = [[] for _ in range(k)]
    for r in sorted(rooms, key=lambda r: -size[r]):
        min(out, key=len).extend(s for s in scans if room[s] == r)
    return [sorted(f) for f in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    sp = json.loads((args.root / "split.json").read_text())
    sp["test"] = [s for s in sp["test"] if (args.root / s / "meta.json").exists()]
    sp["folds"] = folds(sp["test"], args.k)
    (args.root / "split.json").write_text(json.dumps(sp, indent=1))
    print(len(sp["test"]), "scans in", args.k, "folds of", [len(f) for f in sp["folds"]])


if __name__ == "__main__":
    main()
