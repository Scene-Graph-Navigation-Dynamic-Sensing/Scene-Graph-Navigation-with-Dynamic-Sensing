"""Which frozen backbone should the heads share? Same tests as M0, several backbones, one input size.

Backbones: RelateAnything's fine-tuned DINOv3 ViT-S+/16 ("ra"), the released DINOv3 ViT-S+/16 and ViT-B/16.
  re-ID    house_s7003_ep000: first walk -> second walk (as in m0_check)
  names    a linear classifier from a token to the object class, trained on living_room_s0_ep000-005 and tested on
           the house's views of the classes it was trained on (a token-quality probe; the released backbones have
           no name projection, so the zero-shot test of m0_check does not apply to them)
  time     backbone ms per frame

python -m unified_sg.checks.backbone_compare --img_size 672
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unified_sg.checks.m0_check import extract, reid, timing
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.encoder import SceneEncoder

BACKBONES = {"ra_vits16plus": "ra",
             "dinov3_vits16plus": "~/Piumal/models/dinov3-vits16plus-pretrain-lvd1689m",
             "dinov3_vitb16": "~/Piumal/models/dinov3-vitb16-pretrain-lvd1689m"}
TRAIN_EPISODES = [f"living_room_s0_ep{i:03d}" for i in range(6)]
TEST_EPISODE = "house_s7003_ep000"


def probe(Xtr, ytr, Xte, steps=400):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xtr = torch.tensor((Xtr - mu) / sd, device="cuda"); xte = torch.tensor((Xte - mu) / sd, device="cuda")
    y = torch.tensor(ytr, device="cuda")
    lin = torch.nn.Linear(xtr.shape[1], int(ytr.max()) + 1).cuda()
    opt = torch.optim.AdamW(lin.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad(); F.cross_entropy(lin(xtr), y).backward(); opt.step()
    with torch.no_grad():
        return lin(xte).argmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_size", type=int, default=672)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="outputs/unified_sg/backbones")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    test = Episode(f"{a.root}/{TEST_EPISODE}")
    changed = test.changed_objects()
    change_frame = {}
    for e in test.events:
        for o in e["objects"]:
            change_frame.setdefault(int(o), e["frame"])
    res = {}
    for name, bb in BACKBONES.items():
        enc = SceneEncoder(img_size=a.img_size, half=True, backbone=bb)
        d_te = extract(enc, test, 5, out / f"{name}_{TEST_EPISODE}.npz")
        d_tr = [extract(enc, Episode(f"{a.root}/{e}"), 10, out / f"{name}_{e}.npz") for e in TRAIN_EPISODES]
        r = {"reid": reid(d_te, changed, change_frame), "timing": timing(enc, test, list(range(0, test.n_frames, 40)))}
        cls_tr = np.concatenate([d["cls"] for d in d_tr])
        classes = sorted(set(cls_tr))
        keep = np.isin(d_te["cls"], classes)
        ytr = np.array([classes.index(c) for c in cls_tr]); yte = np.array([classes.index(c) for c in d_te["cls"][keep]])
        r["names"] = {"n_train": int(len(ytr)), "n_test": int(keep.sum()), "n_classes": len(classes),
                      "test_classes": sorted(set(d_te["cls"][keep])), "majority": float(np.bincount(yte).max() / len(yte))}
        for k in ["mask_mean", "grid", "text", "appearance"]:
            if k not in d_te:
                continue
            Xtr = np.concatenate([d[k].reshape(len(d[k]), -1) for d in d_tr]).astype(np.float32)
            Xte = d_te[k][keep].reshape(int(keep.sum()), -1).astype(np.float32)
            r["names"][k] = float((probe(Xtr, ytr, Xte) == yte).mean())
        res[name] = r
        print(name, json.dumps({k: (v["top1_static"], v["top1_same_class"]) for k, v in r["reid"].items()
                                if isinstance(v, dict)}), r["names"], r["timing"]["backbone_ms_median"], flush=True)
        del enc; torch.cuda.empty_cache()
    json.dump(res, open(out / f"compare_{a.img_size}.json", "w"), indent=1)

    L = [f"# Backbone comparison, {a.img_size} px input", "",
         f"Re-ID: {TEST_EPISODE}, first walk -> second walk, top-1 static objects / among same class. "
         f"Names: linear probe trained on {', '.join(TRAIN_EPISODES)}, tested on the house.", "",
         "| backbone | backbone ms | re-ID mask_mean | re-ID grid | re-ID grid+size | re-ID text | names mask_mean | names grid | names text |",
         "|---|---|---|---|---|---|---|---|---|"]
    f = lambda r, k: f"{r['reid'][k]['top1_static']:.3f} / {r['reid'][k]['top1_same_class']:.3f}" if k in r["reid"] else "–"
    g = lambda r, k: f"{r['names'][k]:.3f}" if k in r["names"] else "–"
    for name, r in res.items():
        L.append(f"| {name} | {r['timing']['backbone_ms_median']:.1f} | {f(r, 'mask_mean')} | {f(r, 'grid')} | "
                 f"{f(r, 'grid+size')} | {f(r, 'text')} | {g(r, 'mask_mean')} | {g(r, 'grid')} | {g(r, 'text')} |")
    any_r = next(iter(res.values()))["names"]
    L += ["", f"Name probe: {any_r['n_classes']} training classes, {any_r['n_test']} house views of "
          f"{len(any_r['test_classes'])} of them ({', '.join(any_r['test_classes'])}); most common class "
          f"{any_r['majority']:.3f}.", ""]
    open(out / f"compare_{a.img_size}.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
