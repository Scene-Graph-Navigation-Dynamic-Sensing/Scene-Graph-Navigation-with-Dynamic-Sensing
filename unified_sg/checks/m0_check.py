"""M0 checks of the shared encoder on one dynamic episode (ground-truth masks, depth and poses).

1. equivalence  our appearance token == the object feature inside RelateAnything's own forward pass
2. tokens       every --every-th frame: all tokens + geometry for every countable object, cached to npz
3. re-ID        memory = each object's views in the first walk (pass 0), queries = its views in the second walk
                (pass 1); find the right object among all remembered objects. Moved/carried objects are scored
                separately, only on views after their move.
4. names        zero-shot: the `text` token against RelateAnything's text-student embeddings of the episode's
                class names. Shows whether the token carries the object's name.
5. timing       backbone and token time per frame (fp16)
6. picture      RGB | first 3 principal components of the feature map, for a few frames

python -m unified_sg.checks.m0_check --episode /mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/house_s7003_ep000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from unified_sg import ra
from unified_sg.data.dynamic_scenes import Episode
from unified_sg.encoder import SceneEncoder
from unified_sg.geometry import neighbours, object_geometry

TOKEN_KEYS = ["appearance", "text", "mask_mean", "grid", "grid_cov", "surround", "surround_valid"]


# ----------------------------------------------------------------------------- 1
@torch.no_grad()
def equivalence(enc: SceneEncoder, ep: Episode, frames) -> dict:
    """Max |difference| between our appearance tokens and RelSGG.forward's own v_obj (fp32 both)."""
    captured = []
    h = enc.model.spatial_pool.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
    out = []
    for f in frames:
        ids, masks = ep.object_masks(f)
        if len(ids) < 2:
            continue
        rgb = ep.rgb(f)
        ff = enc.features(rgb)
        captured.clear()
        tok = enc.object_tokens(ff, masks)
        ours = captured[0][0].clone()
        assert torch.allclose(ours, tok["appearance"])
        captured.clear()
        m = enc.to_masks(masks)
        cxcywh, cov, fill = enc.region_inputs(m, enc.boxes_from_masks(m), ff.W, ff.H)
        ref = torch.from_numpy(np.stack([ra.mask_raster(x, ra.RASTER_RES) for x in masks])).float().to(enc.device)
        raster_diff = float((cov - ref).abs().max())
        enc.model(enc.preprocess(rgb), cxcywh[None], box_counts=torch.tensor([len(ids)], device=enc.device),
                  targets=None, cov=cov[None], fill=fill[None])
        theirs = captured[0][0]
        out.append(dict(frame=int(f), n=int(len(ids)), raster_max_abs=raster_diff,
                        max_abs=float((ours - theirs).abs().max()),
                        min_cos=float(F.cosine_similarity(ours, theirs, -1).min())))
    h.remove()
    return {"frames": out, "max_abs": max(o["max_abs"] for o in out), "min_cos": min(o["min_cos"] for o in out),
            "raster_max_abs": max(o["raster_max_abs"] for o in out)}


# ----------------------------------------------------------------------------- 2
def extract(enc: SceneEncoder, ep: Episode, every: int, out_path: Path) -> dict:
    rng = np.random.default_rng(0)
    rec = {k: [] for k in ["frame", "obj", "pass", "cls", "centroid", "extent", "shape", "n_px", "nb_idx", "nb_off"]
           + TOKEN_KEYS}
    for f in range(0, ep.n_frames, every):
        ids, masks = ep.object_masks(f)
        if len(ids) == 0:
            continue
        depth, c2w, nodes = ep.depth(f), ep.pose(f), ep.nodes(f)
        geo = [object_geometry(depth, ep.K, c2w, m, rng) for m in masks]
        keep = np.array([g is not None for g in geo])
        if not keep.any():
            continue
        ids, masks, geo = ids[keep], masks[keep], [g for g in geo if g is not None]
        tok = enc.object_tokens(enc.features(ep.rgb(f)), masks)
        cents = np.stack([g["centroid"] for g in geo])
        nb_idx, nb_off = neighbours(cents)
        base = sum(len(x) for x in rec["frame"])                           # global row of this frame's first object
        rec["frame"].append(np.full(len(ids), f)); rec["obj"].append(ids)
        rec["pass"].append(np.full(len(ids), ep.pass_of(f))); rec["cls"].append(np.array([nodes[o]["class"] for o in ids]))
        rec["centroid"].append(cents); rec["extent"].append(np.stack([g["extent"] for g in geo]))
        rec["shape"].append(np.stack([g["shape"] for g in geo])); rec["n_px"].append(masks.reshape(len(ids), -1).sum(1))
        rec["nb_idx"].append(np.where(nb_idx >= 0, nb_idx + base, -1)); rec["nb_off"].append(nb_off)
        for k in TOKEN_KEYS:
            if tok[k] is not None:
                rec[k].append(tok[k].float().cpu().numpy())
    data = {k: np.concatenate(v) for k, v in rec.items() if v}
    for k in ["appearance", "mask_mean", "grid", "surround"]:
        if k in data:
            data[k] = data[k].astype(np.float16)
    np.savez_compressed(out_path, **data)
    return data


# ----------------------------------------------------------------------------- 3
def _unit(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _zs(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)


def reid(d: dict, changed: dict, change_frame: dict) -> dict:
    mem_rows = np.nonzero(d["pass"] == 0)[0]
    objs = np.unique(d["obj"][mem_rows])
    oi = {o: j for j, o in enumerate(objs)}
    q = np.array([i for i in np.nonzero(d["pass"] == 1)[0] if d["obj"][i] in oi
                  and (d["obj"][i] not in changed or d["frame"][i] >= change_frame[d["obj"][i]])])
    target = np.array([oi[o] for o in d["obj"][q]])
    desc = {k: _unit(d[k].reshape(len(d[k]), -1)) for k in ["appearance", "text", "mask_mean", "grid", "surround"]
            if k in d}
    S = {}
    for name, X in desc.items():
        M = _unit(np.stack([X[mem_rows[d["obj"][mem_rows] == o]].mean(0) for o in objs]))
        S[name] = X[q] @ M.T
    le = np.log(np.maximum(d["extent"], 0.01))
    Ms = np.stack([le[mem_rows[d["obj"][mem_rows] == o]].mean(0) for o in objs])
    S["size"] = -np.linalg.norm(le[q][:, None] - Ms[None], axis=-1)
    Mc = np.stack([d["centroid"][mem_rows[d["obj"][mem_rows] == o]].mean(0) for o in objs])
    S["position (reference)"] = -np.linalg.norm(d["centroid"][q][:, None] - Mc[None], axis=-1)
    for k in ["appearance", "grid"]:
        if k in S:
            S[f"{k}+size"] = _zs(S[k]) + _zs(S["size"])

    cls_m = np.array([d["cls"][mem_rows[d["obj"][mem_rows] == o][0]] for o in objs])
    same = cls_m[None] == d["cls"][q][:, None]
    hard = same.sum(1) >= 2
    is_changed = np.array([o in changed for o in d["obj"][q]])
    res = {"n_memory": int(len(objs)), "n_queries": int(len(q)), "n_changed_queries": int(is_changed.sum()),
           "n_with_same_class_rival": int(hard.sum()), "chance": 1 / len(objs)}
    for name, s in S.items():
        top = s.argmax(1) == target
        top_same = np.where(same, s, -np.inf).argmax(1) == target
        res[name] = {"top1_static": float(top[~is_changed].mean()),
                     "top1_moved": float(top[is_changed].mean()) if is_changed.any() else None,
                     "top1_same_class": float(top_same[hard].mean())}
    return res


# ----------------------------------------------------------------------------- 4
def names(enc: SceneEncoder, d: dict) -> dict:
    classes = sorted(set(d["cls"]))
    W = enc.encode_names(classes).float().cpu().numpy()
    W = _unit(W)
    s = _unit(d["text"]) @ W.T
    y = np.array([classes.index(c) for c in d["cls"]])
    rank = (s > s[np.arange(len(y)), y][:, None]).sum(1)
    per = {c: float((rank[y == j] == 0).mean()) for j, c in enumerate(classes)}
    counts = {c: int((y == j).sum()) for j, c in enumerate(classes)}
    nd = np.array([c != "decoration" for c in d["cls"]])
    maj = max(counts.values()) / len(y)
    return {"n_classes": len(classes), "n_obs": int(len(y)), "top1": float((rank == 0).mean()),
            "top5": float((rank < 5).mean()), "top1_without_decoration": float((rank[nd] == 0).mean()),
            "chance_top1": 1 / len(classes), "majority_class_rate": maj, "per_class_top1": per, "per_class_n": counts}


# ----------------------------------------------------------------------------- 5, 6
@torch.no_grad()
def timing(enc: SceneEncoder, ep: Episode, frames) -> dict:
    tb, tt, n = [], [], []
    for f in frames:
        ids, masks = ep.object_masks(f)
        rgb = ep.rgb(f)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ff = enc.features(rgb)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        if len(ids):
            enc.object_tokens(ff, masks)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        tb.append(t1 - t0); tt.append(t2 - t1); n.append(len(ids))
    tb, tt = np.array(tb[3:]) * 1e3, np.array(tt[3:]) * 1e3            # first frames warm up
    return {"backbone_ms_median": float(np.median(tb)), "tokens_ms_median": float(np.median(tt)),
            "objects_per_frame_median": float(np.median(n)), "gpu": torch.cuda.get_device_name()}


@torch.no_grad()
def pca_picture(enc: SceneEncoder, ep: Episode, frames, out: Path):
    rows = []
    for f in frames:
        rgb = ep.rgb(f)
        fm = enc.features(rgb).fmap
        h, w, dd = fm.shape
        X = fm.reshape(-1, dd)
        X = X - X.mean(0)
        _, _, V = torch.pca_lowrank(X, q=3)
        P = (X @ V).reshape(h, w, 3).cpu().numpy()
        P = (P - P.min((0, 1))) / (np.ptp(P, (0, 1)) + 1e-6)
        P = cv2.resize((P * 255).astype(np.uint8), (ep.W, ep.H), interpolation=cv2.INTER_NEAREST)
        inst = ep.instance(f)
        edges = np.zeros(inst.shape, bool)
        edges[:-1] |= inst[:-1] != inst[1:]
        edges[:, :-1] |= inst[:, :-1] != inst[:, 1:]
        vis = rgb.copy(); vis[edges] = (255, 255, 0)
        rows.append(np.concatenate([vis, P], 1))
    img = np.concatenate(rows, 0)
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


# -----------------------------------------------------------------------------
def report(res: dict) -> str:
    e, r, n, t = res["equivalence"], res["reid"], res["names"], res["timing"]
    L = [f"# M0 check: {res['episode']}", "",
         "Ground-truth masks, depth and poses. Backbone: RelateAnything relsgg-vits16plus (DINOv3 ViT-S+/16, "
         f"fine-tuned by RelateAnything), frozen, {res['img_size']}x{res['img_size']} input.", "",
         "## 1. Same features as RelateAnything", "",
         f"Our appearance token against the object feature inside RelateAnything's own forward pass, "
         f"{len(e['frames'])} frames: max |difference| {e['max_abs']:.2e}, min cosine {e['min_cos']:.6f}. "
         f"Our GPU mask raster against RelateAnything's numpy `mask_raster`: max |difference| {e['raster_max_abs']:.1e}.", "",
         "## 2. Tokens", "", f"{res['n_obs']} object views from {res['n_frames']} frames (every {res['every']}th), "
         f"{res['n_objects']} objects. Cached in `{res['tokens_file']}`.", "",
         "## 3. Re-identification: first walk (memory) -> second walk (queries)", "",
         f"{r['n_memory']} remembered objects (chance {r['chance']:.3f}), {r['n_queries']} queries, of which "
         f"{r['n_changed_queries']} are views of moved/carried objects after their move; "
         f"{r['n_with_same_class_rival']} queries have another remembered object of the same class.", "",
         "| descriptor | top-1 static objects | top-1 moved objects | top-1 among same class |", "|---|---|---|---|"]
    fmt = lambda v: "–" if v is None else f"{v:.3f}"
    for k, v in r.items():
        if isinstance(v, dict):
            L.append(f"| {k} | {fmt(v['top1_static'])} | {fmt(v['top1_moved'])} | {fmt(v['top1_same_class'])} |")
    L += ["", "## 4. Does the token carry the name? (zero-shot, text token vs class names)", "",
          f"{n['n_classes']} classes, {n['n_obs']} views. Top-1 {n['top1']:.3f}, top-5 {n['top5']:.3f}, "
          f"top-1 without 'decoration' {n['top1_without_decoration']:.3f}. Chance {n['chance_top1']:.3f}; "
          f"always answering the most common class gives {n['majority_class_rate']:.3f}.", "",
          "| class | views | top-1 |", "|---|---|---|"]
    for c in sorted(n["per_class_n"], key=lambda c: -n["per_class_n"][c]):
        L.append(f"| {c} | {n['per_class_n'][c]} | {n['per_class_top1'][c]:.2f} |")
    L += ["", "## 5. Time per frame", "",
          f"{t['gpu']}, fp16: backbone {t['backbone_ms_median']:.1f} ms, all tokens {t['tokens_ms_median']:.1f} ms "
          f"(median {t['objects_per_frame_median']:.0f} objects per frame).", "",
          "## 6. Feature picture", "", f"`{res['picture']}`: RGB with object outlines | first three principal "
          "components of the feature map.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/house_s7003_ep000")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--out", default="outputs/unified_sg/m0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ep = Episode(a.episode)
    res = {"episode": ep.name, "every": a.every, "img_size": a.img_size}

    enc32 = SceneEncoder(img_size=a.img_size, half=False)
    res["equivalence"] = equivalence(enc32, ep, [100, 500, 900, 1300])
    print("equivalence", res["equivalence"]["max_abs"], res["equivalence"]["min_cos"], flush=True)
    del enc32; torch.cuda.empty_cache()

    enc = SceneEncoder(img_size=a.img_size, half=True)
    tok_file = out / f"tokens_{ep.name}.npz"
    d = extract(enc, ep, a.every, tok_file)
    res.update(n_obs=int(len(d["obj"])), n_frames=int(len(np.unique(d["frame"]))),
               n_objects=int(len(np.unique(d["obj"]))), tokens_file=str(tok_file))
    print("tokens", res["n_obs"], flush=True)

    changed = ep.changed_objects()
    change_frame = {}
    for e in ep.events:
        for o in e["objects"]:
            change_frame.setdefault(int(o), e["frame"])
    res["reid"] = reid(d, changed, change_frame)
    res["names"] = names(enc, d)
    res["timing"] = timing(enc, ep, list(range(0, ep.n_frames, 40)))
    pic = out / f"features_{ep.name}.jpg"
    pca_picture(enc, ep, [120, 600, 1000], pic)
    res["picture"] = str(pic)
    json.dump(res, open(out / "m0_metrics.json", "w"), indent=1)
    txt = report(res)
    open(out / "m0_report.md", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
