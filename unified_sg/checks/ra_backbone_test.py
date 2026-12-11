"""Can RelateAnything's frozen relation head run on the tracker's ViT (released DINOv3 ViT-S+/16) instead of RA's own
fine-tuned copy? Same frames, same ground-truth masks, RA's predicate vocabulary set to our relations (RA is open
vocabulary through its text student). Backbone (a) RA's copy, (b) released DINOv3 weights loaded into RA's backbone
(RA's frozen layer fusion and head unchanged). Scored against the Infinigen scene graph of each frame's state.
python -m unified_sg.checks.ra_backbone_test house_s7003_ep000 [n_frames]
"""
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from unified_sg import ra
from unified_sg.data.sources import open_episode

RELS = ["on", "in", "near", "under", "mounted on", "part of"]
GT_MAP = {"on": "on", "in": "in", "near": "near", "under": "under", "mounted_on": "mounted on", "part_of": "part of"}
PLAIN = "/home/ravindu/Piumal/models/dinov3-vits16plus-pretrain-lvd1689m"


def auroc(pos, neg):
    from scipy.stats import rankdata
    s = np.concatenate([pos, neg]); r = rankdata(s)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / max(len(pos) * len(neg), 1))


def run(api, ep, frames):
    res = []                       # (frame, s, o, scores[V], pair_score)
    for f in frames:
        ids, masks = ep.object_masks(f, min_px=300)
        if len(ids) < 2:
            continue
        rgb = ep.rgb(f)
        ys = [np.nonzero(m) for m in masks]
        boxes = np.array([[x.min(), y.min(), x.max() + 1, y.max() + 1] for y, x in ys], np.float32)
        img_t, W, H = api._to_chw(rgb[..., ::-1].copy(), api.img_size)
        b = boxes.copy(); b[:, [0, 2]] /= W; b[:, [1, 3]] /= H
        bt = torch.from_numpy(np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0],
                                        b[:, 3] - b[:, 1]], -1)).unsqueeze(0).to(api.device)
        cov, fill = api._rasterize(masks, boxes, W, H)
        with torch.no_grad():
            out = api.model(img_t.to(api.device), bt, box_counts=torch.tensor([len(ids)], device=api.device),
                            targets=None, cov=cov.to(api.device), fill=fill.to(api.device))
        sc = api.contract.scores(out["logits"][0].float(), out["pair_logits"][0].float()).cpu().numpy()
        si, oi = out["sub_idx"][0].cpu().numpy(), out["obj_idx"][0].cpu().numpy()
        val = out["valid_mask"][0].cpu().numpy().astype(bool)
        for k in np.nonzero(val & (si < len(ids)) & (oi < len(ids)) & (si != oi))[0]:
            res.append((f, int(ids[si[k]]), int(ids[oi[k]]), sc[k]))
    return res


def main():
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    ep = open_episode(name)
    frames = np.linspace(0, ep.n_frames - 1, n).astype(int)
    from relsgg.api import RelateAnything
    api = RelateAnything.from_checkpoint(ra.ra_checkpoint(), predicates=RELS, device="cuda")
    out = {"RA backbone": run(api, ep, frames)}
    from transformers import AutoModel
    sd = AutoModel.from_pretrained(PLAIN).state_dict()
    miss = api.model.backbone.model.load_state_dict(sd, strict=False)
    print("loaded released DINOv3 into RA backbone; missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys))
    out["released DINOv3 (tracker ViT)"] = run(api, ep, frames)
    # ground truth relations per (frame, s, o)
    gt = {}
    for f in frames:
        g = ep.graph(ep.state_index(int(f)))
        d = defaultdict(set)
        for e in g["edges"]:
            if isinstance(e["subject"], int) and isinstance(e["object"], int) and e["relation"] in GT_MAP:
                d[(e["subject"], e["object"])].add(GT_MAP[e["relation"]])
        gt[int(f)] = d
    keys = {}
    for lab, res in out.items():
        top = {}
        pos, neg = [], []
        hit, tot, per = 0, 0, defaultdict(lambda: [0, 0])
        for f, s, o, sc in res:
            rels = gt[int(f)].get((s, o), set())
            top[(f, s, o)] = int(sc.argmax())
            (pos if rels else neg).append(float(sc.max()))
            if rels:
                p = RELS[int(sc.argmax())]
                tot += 1; hit += p in rels
                for r in rels:
                    per[r][1] += 1; per[r][0] += p == r
        keys[lab] = top
        print(f"\n[{lab}] pairs scored {len(res)}, with a GT relation {tot}")
        print(f"   related-vs-unrelated pair AUROC (max score) {auroc(np.array(pos), np.array(neg)):.3f}")
        print(f"   top-1 relation correct on related pairs: {hit / max(tot, 1):.3f}")
        print("   per GT relation (recall of top-1): " + ", ".join(f"{r} {a}/{b}" for r, (a, b) in sorted(per.items())))
        print("   predicted top-1 distribution:", dict(Counter(RELS[v] for v in top.values()).most_common()))
    a, b = list(keys.values())
    common = set(a) & set(b)
    print(f"\ntop-1 agreement between the two backbones: {np.mean([a[k] == b[k] for k in common]):.3f} over {len(common)} pairs")


if __name__ == "__main__":
    main()
