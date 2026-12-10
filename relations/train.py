#!/usr/bin/env python3
"""Stage 1: fine-tune RelateAnything's relation head on 3RScan / 3DSSG, backbone frozen (cached).

Starts from the released weights (EMA) and trains everything after the backbone: pair sampler,
geometry and box encoders, pair projection, relation transformer, deformable read, interaction
block, the two query experts and the routing gate, with RelateAnything's own objective (InfoNCE
over the vocabulary, direction hinge, sigmoid and background terms, sampler BCE). The text
embeddings of the vocabulary are fixed, so the head stays open-vocabulary.

    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=2 python relations/train.py --root DATA --out runs/stage1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relations import ra_model  # noqa: E402
from relations.frames import Scan, TrainFrames, collate  # noqa: E402
from relations.vocab import LABELS, PHRASES, SYMMETRIC  # noqa: E402


@torch.no_grad()
def val_loss(model, frames, device, batch):
    model.train()                    # the objective is only built in training mode paths; no grad here
    tot, n = 0.0, 0
    for i in range(0, len(frames), batch):
        b = collate([frames[j] for j in range(i, min(i + batch, len(frames)))], device)
        out = ra_model.run(model, b, b.pop("targets"))
        tot += float(out["loss"]) * min(batch, len(frames) - i)
        n += min(batch, len(frames) - i)
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = batch x accum)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feats", choices=list(ra_model.FEATS), default="ra",
                    help="cached backbone: RelateAnything's (ra) or the tracker's DINOv3 (tracker, adds an adapter)")
    ap.add_argument("--init", type=Path, default=None, help="start from this fine-tuned head (stage 2: the stage-1 head)")
    ap.add_argument("--use3d", action="store_true", help="add the 3D pair cues branch (relations/geometry3d.py)")
    ap.add_argument("--lr3d", type=float, default=1e-3, help="learning rate of the new 3D branch")
    ap.add_argument("--fold", type=int, default=None,
                    help="cross-validation: train on every fold of split.json but this one, log loss on it")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    split = json.loads((args.root / "split.json").read_text())
    if args.fold is not None:      # the held-out fold's loss is logged, never used to pick anything
        tr_scans = [s for i, f in enumerate(split["folds"]) if i != args.fold for s in f]
        va_scans = split["folds"][args.fold]
    else:
        tr_scans, va_scans = split["train"], split["val"]
    split = {"train": tr_scans}
    fn = ra_model.FEATS[args.feats]
    train = TrainFrames([Scan(args.root / s, fn, args.use3d) for s in tr_scans], flip=True)
    val = TrainFrames([Scan(args.root / s, fn, args.use3d) for s in va_scans], flip=False)
    val_frames = [val[i] for i in range(len(val))]
    print(f"train {len(train)} frames ({len(split['train'])} scans), val {len(val)} frames", flush=True)

    ra = ra_model.load(PHRASES, head=args.init, device=dev)
    model = ra.model
    if args.feats != "ra" and not hasattr(model, "feat_adapter"):
        ra_model.add_adapter(model)
    if args.use3d:
        ra_model.add_geo3d(model)
    ra_model.prepare_for_training(model, [p in SYMMETRIC for p in LABELS])
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.2f} M parameters (backbone frozen)", flush=True)
    new3d = {id(p) for p in getattr(model, "geo3d", torch.nn.Module()).parameters()}
    decay = [p for p in params if p.ndim >= 2 and id(p) not in new3d]
    no_decay = [p for p in params if p.ndim < 2 and id(p) not in new3d]
    groups = [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}]
    if new3d:
        groups.append({"params": [p for p in params if id(p) in new3d], "weight_decay": args.wd, "lr": args.lr3d})
    opt = torch.optim.AdamW(groups, lr=args.lr)
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=4,
                                         collate_fn=lambda b: b, drop_last=True, persistent_workers=True)
    total = args.epochs * (len(loader) // args.accum)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    hist = [{"epoch": 0, "val_loss": val_loss(model, val_frames, dev, args.batch)}]
    print(f"epoch 0 val loss {hist[0]['val_loss']:.4f}", flush=True)
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()
        t0, run = time.time(), {}
        opt.zero_grad(set_to_none=True)
        for it, frames in enumerate(loader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                b = collate(frames, dev)
                out = ra_model.run(model, b, b.pop("targets"))
            (out["loss"] / args.accum).backward()
            if (it + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); step += 1
                opt.zero_grad(set_to_none=True)
            for k, v in out["loss_dict"].items():
                run[k] = run.get(k, 0.0) + float(v)
        tr = {k: v / len(loader) for k, v in run.items()}
        vl = val_loss(model, val_frames, dev, args.batch)
        torch.cuda.empty_cache()
        hist.append({"epoch": ep, "val_loss": vl, **tr})
        print(f"epoch {ep} train {tr['loss_total']:.4f} (nce {tr['loss_nce']:.3f} sig {tr['loss_sig']:.3f} "
              f"rel {tr['loss_rel']:.3f}) val {vl:.4f} | {time.time() - t0:.0f}s", flush=True)
        torch.save({"head": ra_model.head_state(model), "vocab": PHRASES, "epoch": ep, "args": vars(args) | {
            "root": str(args.root), "out": str(args.out)}}, args.out / "head.pt")
        (args.out / "history.json").write_text(json.dumps(hist, indent=1))


if __name__ == "__main__":
    main()
