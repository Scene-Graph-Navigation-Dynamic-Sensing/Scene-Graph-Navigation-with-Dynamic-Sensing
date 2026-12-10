#!/usr/bin/env python3
"""Score every cached frame of a split with RelateAnything (original or fine-tuned head).

Writes <scan>/ra_<tag>.npz in the format of main's evaluation/relations/ra_predict.py (sub, obj,
frame, scores, vocab: every kept pair of every frame, every predicate, the score contract applied),
so main's score_relations.py and relations/evaluate.py both read it.

    python relations/predict.py --root DATA --split test --tag original --vocab main
    python relations/predict.py --root DATA --split test --tag stage1 --head runs/stage1/head.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relations import ra_model  # noqa: E402
from relations.frames import Scan, collate  # noqa: E402
from relations.vocab import MAIN_VOCAB, PHRASES  # noqa: E402


@torch.no_grad()
def score_scan(ra, scan: Scan):
    """Every kept pair of every frame with at least two regions."""
    S, O, F, SC = [], [], [], []
    for f in range(len(scan)):
        if scan.n[f] < 2:
            continue
        fr = scan.frame(f)
        out = ra_model.run(ra.model, collate([fr], ra.device))
        N = len(fr["oids"])
        scores = ra.contract.scores(out["logits"][0].float(), out["pair_logits"][0].float()).cpu().numpy()
        s, o = out["sub_idx"][0].cpu().numpy(), out["obj_idx"][0].cpu().numpy()
        keep = out["valid_mask"][0].cpu().numpy().astype(bool) & (s < N) & (o < N) & (s != o)
        S.append(fr["oids"][s[keep]]); O.append(fr["oids"][o[keep]])
        F.append(np.full(int(keep.sum()), f)); SC.append(scores[keep].astype(np.float16))
    cat = lambda x, empty: np.concatenate(x) if x else empty   # noqa: E731
    return (cat(S, np.zeros(0, int)), cat(O, np.zeros(0, int)), cat(F, np.zeros(0, int)),
            cat(SC, np.zeros((0, len(ra.predicates)), np.float16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--head", type=Path, default=None, help="fine-tuned head (default: the original model)")
    ap.add_argument("--vocab", choices=["ours", "main"], default="ours")
    ap.add_argument("--feats", choices=list(ra_model.FEATS), default="ra")
    ap.add_argument("--cv", type=Path, default=None,
                    help="cross-validation run dir: fold k's scans are scored with <cv>/fold<k>/head.pt")
    args = ap.parse_args()
    vocab = MAIN_VOCAB if args.vocab == "main" else PHRASES
    split = json.loads((args.root / "split.json").read_text())
    jobs = ([(args.cv / f"fold{k}" / "head.pt", f) for k, f in enumerate(split["folds"])] if args.cv
            else [(args.head, split[args.split])])
    for head, scans in jobs:
        ra = ra_model.load(vocab, head=head, device="cuda")
        print(head or "original model", "| vocabulary", len(vocab), "| contract", ra.contract.describe())
        for name in scans:
            sdir = args.root / name
            s, o, f, sc = score_scan(ra, Scan(sdir, ra_model.FEATS[args.feats], hasattr(ra.model, "geo3d")))
            np.savez_compressed(sdir / f"ra_{args.tag}.npz", sub=s, obj=o, frame=f, scores=sc, vocab=np.array(vocab))
            print(f"{name}: {len(s)} scored pairs", flush=True)


if __name__ == "__main__":
    main()
