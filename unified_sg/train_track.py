"""Train and evaluate the track head (M2).

1. Teacher forcing: run the tracker with ground-truth ids on the training episodes and collect one sample per frame.
2. Train the head on those samples (loss: -log P of the right node, or of "new" / "not found").
3. On-policy rounds (DAgger with scheduled sampling): run the tracker with the head itself, but each frame takes the
   ground-truth assignment with probability p_gt (0.5 -> 0 over the rounds), so the memory carries the head's own
   mistakes in growing share; collect samples labelled the same way, retrain on all.
   (Not back-propagation through time: the memory update is not differentiable. The rounds expose the head to the
   memory states its own decisions produce, which is what the T-frame rollouts of 3DMOTFormer are for.)
4. Choose the rule baseline's threshold and the head's checkpoint on the validation episodes (IDF1), then report
   both on the test episode(s).

python -m unified_sg.train_track --cache outputs/unified_sg/cache --tag ra_672_s3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from unified_sg.cues import CUE_NAMES
from unified_sg.data.dynamic_scenes import DEFAULT_ROOT, Episode
from unified_sg.heads.track import TrackHead
from unified_sg.metrics_track import evaluate
from unified_sg.tracker import EpisodeCache, run

TRAIN = [f"living_room_s0_ep{i:03d}" for i in range(4)]
VAL = ["living_room_s0_ep004", "living_room_s0_ep005"]
TEST = ["house_s7003_ep000"]


def cache_path(cache: str, name: str, tag: str) -> str:
    """tag "dinov3-vits16plus_672" (any stride) or a full "..._s3" tag; episodes from any source."""
    import glob
    from unified_sg.data.sources import file_name
    hits = sorted(glob.glob(f"{cache}/{file_name(name)}_{tag}.npz") or glob.glob(f"{cache}/{file_name(name)}_{tag}_s*.npz"))
    if not hits:
        raise FileNotFoundError(f"{name} ({tag})")
    return hits[0]


def loss_of(head, s, device):
    t = lambda a: torch.from_numpy(a).to(device)
    Nd = len(s["label"])
    T = s["det_tok"].shape[1]
    mt = s["mem_tok"] if s["mem_tok"] is not None else np.zeros((0, T), np.float32)
    mg = s["mem_geo"] if s["mem_geo"] is not None else np.zeros((0, 9), np.float32)
    logP = head(t(s["det_tok"]), t(s["det_geo"]), t(mt), t(mg), t(s["cue"]))
    Nm = mt.shape[0]
    lab = s["label"]
    terms = [logP[i, lab[i]] if lab[i] >= 0 else logP[i, Nm] for i in range(Nd)]
    unmatched = np.setdiff1d(np.arange(Nm), lab[lab >= 0])
    terms += [logP[Nd, j] for j in unmatched]
    return -torch.stack(terms).mean()


def train(head, samples, val_samples, epochs, lr, device, log):
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(samples))
    best, best_state = 1e9, None
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        head.train()
        tot = 0.0
        for k in rng.permutation(len(samples)):
            loss = loss_of(head, samples[k], device)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        head.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_of(head, s, device).item() for s in val_samples]))
        log(f"  epoch {ep}: train {tot / len(samples):.4f}  val {vl:.4f}")
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/unified_sg/cache")
    ap.add_argument("--tag", default="ra_672_s3")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=1, help="on-policy rounds after teacher forcing")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="outputs/unified_sg/m2")
    ap.add_argument("--no_tok", action="store_true", help="head sees cues and geometry only, no appearance tokens")
    ap.add_argument("--tok_drop", type=float, default=0.0)
    ap.add_argument("--gate", type=float, default=None, help="metres; head may only match nodes this close (or dormant)")
    ap.add_argument("--name", default="", help="suffix for output files")
    ap.add_argument("--mode", default="pair", choices=["tokens", "pair"])
    ap.add_argument("--n_vert", type=lambda x: int(x) if x.isdigit() else x, default="vox512")
    ap.add_argument("--splits", default=None, help="json with train / val / test episode lists (any source)")
    ap.add_argument("--edge_update", action="store_true", help="rewrite pair embeddings after every block")
    ap.add_argument("--presence", type=float, nargs=2, default=None, metavar=("COS", "DEPTH"),
                    help="presence check thresholds (needs pooled feature maps next to the caches)")
    ap.add_argument("--no_v0", action="store_true", help="skip the rule v0 baseline")
    a = ap.parse_args()
    PRES = dict(cos=a.presence[0], depth=a.presence[1]) if a.presence else None

    def R(ep, mode, *args, **kw):
        return run(ep, mode, *args, n_vert=a.n_vert, presence_check=PRES, **kw)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"train{a.name}.log", "a")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()
    torch.manual_seed(0)
    device = "cuda"
    global TRAIN, VAL, TEST
    if a.splits:
        sp = json.load(open(a.splits))
        TRAIN, VAL, TEST = sp["train"], sp["val"], sp["test"]

    def load(names):
        out, kept = [], []
        for n in names:
            try:
                out.append(EpisodeCache(cache_path(a.cache, n, a.tag))); kept.append(n)
            except FileNotFoundError:
                log(f"  no cache for {n}, skipped")
        return out, kept
    (tr, TRAIN), (va, VAL), (te, TEST) = load(TRAIN), load(VAL), load(TEST)
    events = {n: (ep.events if ep.events is not None else Episode(f"{a.root}/{n}").events)
              for ep, n in zip(tr + va + te, TRAIN + VAL + TEST)}
    log(f"episodes: {len(tr)} train, {len(va)} val, {len(te)} test")
    log(f"args: {vars(a)}")
    log(f"tokens: {tr[0].parts}, dim {tr[0].token.shape[1]}")

    t0 = time.time()
    samples = [s for ep in tr for s in R(ep, "gt", collect=True)[2]]
    val_samples = [s for ep in va for s in R(ep, "gt", collect=True)[2]]
    log(f"teacher-forced samples: {len(samples)} train, {len(val_samples)} val ({time.time() - t0:.0f} s)")
    cues = np.concatenate([s["cue"].reshape(-1, s["cue"].shape[-1]) for s in samples if s["cue"].size])
    head = TrackHead(tok_dim=tr[0].token.shape[1], n_cue=samples[0]["cue"].shape[-1], mode=a.mode, edge_update=a.edge_update).to(device)
    if a.mode == "pair":                       # fixed whitened PCA of the training tokens
        X = np.concatenate([ep.token for ep in tr])
        mu = X.mean(0)
        _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
        k = head.pca_W.shape[1]
        head.pca_mu.copy_(torch.from_numpy(mu))
        head.pca_W.copy_(torch.from_numpy((Vt[:k].T / (sv[:k] / np.sqrt(len(X)))).astype(np.float32)))
    if a.no_tok:
        head.tok_scale.zero_()
    head.tok_drop = a.tok_drop
    head.cue_mu.copy_(torch.from_numpy(cues.mean(0))); head.cue_sd.copy_(torch.from_numpy(cues.std(0) + 1e-3))
    log(f"head parameters: {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M")

    def val_idf1():
        return float(np.mean([evaluate(ep, *R(ep, "head", head, gate=a.gate)[:2], events[n])["idf1"] for ep, n in zip(va, VAL)]))

    log("round 0 (teacher forcing)")
    train(head, samples, val_samples, a.epochs, a.lr, device, log)
    hist = [(val_idf1(), {k: v.clone() for k, v in head.state_dict().items()})]
    log(f"  val IDF1 {hist[-1][0]:.4f}")
    for r in range(a.rounds):
        p_gt = 0.5 * (1 - r / max(a.rounds - 1, 1)) if a.rounds > 1 else 0.0
        new = [s for ep in tr for s in R(ep, "head", head, collect=True, gate=a.gate, p_gt=p_gt,
                                         rng=np.random.default_rng(r))[2]]
        samples = samples + new
        log(f"round {r + 1} (on-policy, p_gt {p_gt:.2f}): +{len(new)} samples")
        train(head, samples, val_samples, a.epochs, a.lr / 2, device, log)
        hist.append((val_idf1(), {k: v.clone() for k, v in head.state_dict().items()}))
        log(f"  val IDF1 {hist[-1][0]:.4f}")
    best = int(np.argmax([h[0] for h in hist]))
    head.load_state_dict(hist[best][1])
    torch.save({"state": head.state_dict(), "tok_dim": tr[0].token.shape[1], "parts": tr[0].parts, "mode": a.mode,
                "n_vert": a.n_vert, "edge_update": a.edge_update, "presence": PRES},
               out / f"track_head_{a.tag}{a.name}.pt")
    log(f"kept round {best} (val IDF1 {hist[best][0]:.4f})")

    thrs = [0.3, 0.4, 0.45, 0.5, 0.6, 0.7]
    rule_thr, rule_val = {}, {}
    for v in ((1,) if a.no_v0 else (0, 1)):
        vr = {t: float(np.mean([evaluate(ep, *R(ep, "rule", rule_thr=t, rule_version=v)[:2],
                                         events[n])["idf1"] for ep, n in zip(va, VAL)])) for t in thrs}
        rule_thr[v] = max(vr, key=vr.get); rule_val[v] = vr
        log(f"rule v{v} threshold {rule_thr[v]} (val IDF1 {vr[rule_thr[v]]:.4f})")

    res = {}
    for split, eps, names in [("val", va, VAL), ("test", te, TEST)]:
        for ep, n in zip(eps, names):
            res[n] = {"split": split}
            if not a.no_v0:
                res[n]["rule_v0"] = evaluate(ep, *R(ep, "rule", rule_thr=rule_thr[0], rule_version=0)[:2], events[n])
            res[n].update({
                      "rule_v1": evaluate(ep, *R(ep, "rule", rule_thr=rule_thr[1], rule_version=1)[:2], events[n]),
                      "head": evaluate(ep, *R(ep, "head", head, gate=a.gate)[:2], events[n]),
                      "gt_memory": evaluate(ep, *R(ep, "gt")[:2], events[n])})
            log(f"{n} ({split}): " + json.dumps({k: {m: v[m] for m in ["idf1", "id_switches", "n_tracks", "moved_kept",
                                                                           "removed_dormant", "false_dormant"]}
                                                  for k, v in res[n].items() if isinstance(v, dict)}))
    json.dump({"rule_thr": rule_thr, "rule_val": rule_val, "args": vars(a), "results": res}, open(out / f"results_{a.tag}{a.name}.json", "w"), indent=1,
              default=float)


if __name__ == "__main__":
    main()
