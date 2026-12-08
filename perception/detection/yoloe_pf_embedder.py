"""YOLOE-26 prompt-free as the whole perception front end: masks, names and visual embeddings from ONE model.

Per detection, from a single forward pass of yoloe-26*-seg-pf.pt:

  mask        instance mask at the input image's resolution (retina masks, see below)
  label       YOLOE's own class: argmax over its built-in 4,585-word vocabulary
  topk        the top-k (vocabulary index, probability) pairs of that same anchor, for soft voting
  embedding   a 512-d object embedding in YOLOE's text space (MobileCLIP2 + RepRTA), L2-normalised;
              no CLIP / NOVIC model is involved

Where the embedding comes from. The prompt-free head scores an anchor's class feature f (384-d at every level for
26x) with a fused vocabulary layer, logits = V f + c. Ultralytics built V by folding the text-prompt head's last
class conv, its contrastive BatchNorm and the vocabulary's text embeddings T (4585 x 512) into one matrix, so
V = T W for some 512 x 384 W. W is not stored, but T is (re-encode the 4,585 names with the text model) and the
fold is exact, so W = lstsq(T, V) recovers it with a relative residual of 2e-4 on 26x (all three levels). The
object embedding is e = W f + b: the vector the head compares with every word's text embedding. It ranks the
vocabulary exactly as YOLOE does, and can also be compared with ANY new text (open-vocabulary queries) through
the text model's get_text_pe. The fit is computed once per weights file and cached (.npz next to the weights or in
data/cache).

Detections are matched back to their anchor exactly: the end-to-end head returns each output row's 32 mask
coefficients, which are unique per anchor, so the row -> anchor index is an exact lookup (no box re-matching).

Two fixes over perception/detection/tracked_yoloe_detector.py, both measured by scripts/eval_yoloe_only_frontend.py:
  * frames are passed as BGR (Ultralytics' convention for numpy input);
  * masks are taken with retina_masks=True. Without it Ultralytics returns masks in the padded letterbox frame
    (e.g. 608 x 1024 for a 640 x 363 frame at imgsz 1024), and resizing that straight to the image size, as the
    tracked detector does, stretches every mask vertically by the padding (~5%).

Tracking: BoT-SORT is run here rather than through model.track(), so each track id stays attached to its
detection's embedding and scores (Ultralytics' tracker callback re-indexes results and drops that link). With
reid=True the YOLOE embeddings are BoT-SORT's appearance features (with_reid, model "auto": features supplied by
the detector), i.e. still a single-model front end.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PFDetection:
    bbox: np.ndarray                  # [x1, y1, x2, y2] pixels of the input image
    mask: np.ndarray                  # HxW bool
    conf: float                       # YOLOE's class score of `label`
    label: str                        # YOLOE's own class name
    cls: int                          # its vocabulary index
    topk: list[tuple[int, float]]     # top-k (vocabulary index, sigmoid probability) of this anchor
    embedding: np.ndarray             # (512,) unit vector in YOLOE text space
    track_id: int = -1                # filled by YOLOETracker


@dataclass
class PFStats:
    frames: int = 0
    detections: int = 0
    duplicate_anchor_rows: int = 0    # end2end top-k can return one anchor twice with two classes; kept once
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def fit_text_projection(pf_model, text_model_weights: str, device: str = "cuda") -> dict:
    """Recover W, b per head level (vocab = T W + 1 c) by least squares against the vocabulary's text embeddings."""
    import torch
    from ultralytics import YOLOE

    head = pf_model.model.model[-1]
    names = [pf_model.names[i] for i in range(len(pf_model.names))]
    tm = YOLOE(text_model_weights).to(device)
    with torch.no_grad():
        T = torch.cat([tm.get_text_pe(names[i:i + 512])[0] for i in range(0, len(names), 512)]).float().cpu()
    out = {"T": T.numpy().astype(np.float32)}
    A = torch.cat([T, torch.ones(len(T), 1)], 1).double()
    for i, lr in enumerate(head.lrpc):
        V = lr.vocab.weight.detach().float().cpu().reshape(lr.vocab.weight.shape[0], -1)
        c = lr.vocab.bias.detach().float().cpu()
        Y = torch.cat([V, c[:, None]], 1).double()
        X = torch.linalg.lstsq(A, Y).solution                     # (513, F+1)
        rel = float((A @ X - Y).norm() / Y.norm())
        out[f"W{i}"] = X[:-1, :-1].float().numpy()                  # (512, F): embedding = W f + b
        out[f"b{i}"] = X[:-1, -1].float().numpy()
        out[f"residual{i}"] = np.float32(rel)
        logger.info("YOLOE text projection level %d: relative residual %.2e", i, rel)
        if rel > 1e-2:
            logger.warning("level %d projection residual %.3f is high: the embedding may not match YOLOE's scores", i, rel)
    del tm
    return out


class YOLOEPromptFree:
    """YOLOE-seg-pf with per-detection label, top-k scores and text-space embedding (no tracking)."""

    def __init__(self, weights: str, text_model_weights: str | None = None, conf_thresh: float = 0.15,
                 iou_thresh: float = 0.5, img_size: int = 1024, device: str = "cuda", topk: int = 10,
                 projection_cache: str | None = None, retina_masks: bool = True):
        import torch
        from ultralytics import YOLOE

        self.torch = torch
        self.weights = str(weights)
        self.model = YOLOE(weights)
        self.conf, self.iou, self.img_size, self.device = conf_thresh, iou_thresh, img_size, device
        self.topk, self.retina = topk, retina_masks
        self.names = self.model.names
        self.head = self.model.model.model[-1]
        if not hasattr(self.head, "lrpc"):
            raise ValueError(f"{weights} is not a prompt-free (-pf) YOLOE model")
        self.nm = self.head.nm
        cache = Path(projection_cache) if projection_cache else Path(weights).with_suffix(".textproj.npz")
        if cache.exists():
            p = dict(np.load(cache))
        else:
            if not text_model_weights:
                text_model_weights = str(weights).replace("-seg-pf.pt", "-seg.pt")
            p = fit_text_projection(self.model, text_model_weights, device)
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, **p)
            except OSError as e:
                logger.warning("could not cache the text projection at %s: %s", cache, e)
        self.vocab_text = p["T"]                                         # (4585, 512), unit rows
        self.W = [torch.as_tensor(p[f"W{i}"]) for i in range(self.head.nl)]
        self.b = [torch.as_tensor(p[f"b{i}"]) for i in range(self.head.nl)]
        self.stats = PFStats()
        self._cap: dict = {}
        self._hooks = [lr.register_forward_hook(self._lrpc_hook(i)) for i, lr in enumerate(self.head.lrpc)]
        self._hooks.append(self.head.register_forward_hook(self._head_hook))
        self._moved = False

    # ── hooks: the per-level class features and kept-anchor masks, then the head's raw outputs ──
    def _lrpc_hook(self, i):
        def hook(module, inp, out):
            self._cap[f"feat{i}"] = inp[0].detach()                     # (1, F, H, W) class feature
            self._cap[f"keep{i}"] = out[2].detach()                     # (H*W,) anchors kept by the pf filter
        return hook

    def _head_hook(self, module, inp, out):
        (y, _proto), preds = out
        self._cap["y"] = y.detach()                                     # (1, max_det, 6 + nm) post-top-k rows
        self._cap["scores"] = preds["scores"].detach()                  # (1, nc, N_kept) logits
        self._cap["mc"] = preds["mask_coefficient"].detach()            # (1, nm, N_kept)
        x0 = inp[0][0]
        s = float(module.stride[0])
        self._cap["img_hw"] = (int(round(x0.shape[2] * s)), int(round(x0.shape[3] * s)))

    def detect(self, image_rgb: np.ndarray) -> list[PFDetection]:
        torch = self.torch
        from ultralytics.utils import ops
        t0 = time.time()
        h, w = image_rgb.shape[:2]
        self._cap.clear()
        r = self.model.predict(np.ascontiguousarray(image_rgb[..., ::-1]), conf=self.conf, iou=self.iou,
                               imgsz=self.img_size, device=self.device, retina_masks=self.retina, verbose=False)[0]
        self.stats.frames += 1
        if r.boxes is None or len(r.boxes) == 0 or "y" not in self._cap:
            self.stats.seconds += time.time() - t0
            return []
        y = self._cap["y"][0]
        rows = y[y[:, 4] > self.conf]                                   # what Ultralytics' end2end "NMS" keeps
        mc_kept = self._cap["mc"][0]                                    # (nm, N_kept)
        # result row -> head row: same boxes after scale_boxes and the same score (robust to the empty-mask filter)
        rb = ops.scale_boxes(self._cap["img_hw"], rows[:, :4].clone(), (h, w))
        res_xyxy = r.boxes.xyxy
        d = (res_xyxy[:, None, :4] - rb[None]).abs().sum(-1) + 1e3 * (r.boxes.conf[:, None] - rows[None, :, 4]).abs()
        row_of = d.argmin(1)
        # head row -> kept-anchor column, exactly, through its mask coefficients
        col = (mc_kept.T[None] - rows[row_of, 6:6 + self.nm][:, None]).abs().sum(-1).argmin(1)     # (n,)
        # kept-anchor column -> (level, position) -> class feature
        keeps = [self._cap[f"keep{i}"] for i in range(self.head.nl)]
        glob = torch.cat(keeps).nonzero().flatten()[col]
        sizes = torch.as_tensor([len(k) for k in keeps], device=glob.device)
        starts = torch.cumsum(sizes, 0) - sizes
        level = (glob[:, None] >= starts[None]).sum(1) - 1
        probs = self._cap["scores"][0][:, col].sigmoid().T                                       # (n, nc)
        tp, ti = probs.topk(self.topk, dim=1)
        embs = []
        for j in range(len(col)):
            L = int(level[j])
            f = self._cap[f"feat{L}"][0].flatten(1)[:, int(glob[j] - starts[L])].float().cpu()
            e = self.W[L] @ f + self.b[L]
            embs.append((e / e.norm().clamp_min(1e-8)).numpy())
        masks = r.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != (h, w):                                   # only without retina masks
            import cv2
            masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) for m in masks]) > 0
        boxes = res_xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        tp, ti = tp.cpu().numpy(), ti.cpu().numpy()
        out, seen = [], {}
        for j in range(len(col)):
            c = int(col[j])
            if c in seen:                                               # same anchor, second-best class: keep one
                self.stats.duplicate_anchor_rows += 1
                k = seen[c]
                if confs[j] <= out[k].conf:
                    continue
                out[k] = None
            seen[c] = len(out)
            out.append(PFDetection(bbox=boxes[j], mask=masks[j], conf=float(confs[j]), label=str(self.names[int(cls[j])]),
                                   cls=int(cls[j]), topk=[(int(a), float(b)) for a, b in zip(ti[j], tp[j])],
                                   embedding=embs[j].astype(np.float32)))
        out = [o for o in out if o is not None]
        self.stats.detections += len(out)
        self.stats.seconds += time.time() - t0
        return out

    def text_embeddings(self, texts: list[str], text_model_weights: str | None = None) -> np.ndarray:
        """Unit text embeddings of arbitrary words in the same space as the detection embeddings."""
        torch = self.torch
        from ultralytics import YOLOE
        if not hasattr(self, "_text_model"):
            self._text_model = YOLOE(text_model_weights or self.weights.replace("-seg-pf.pt", "-seg.pt"))
            self._text_model.to(self.device)
        with torch.no_grad():
            pe = torch.cat([self._text_model.get_text_pe(texts[i:i + 512])[0] for i in range(0, len(texts), 512)])
        pe = pe.float().cpu().numpy()
        return pe / np.linalg.norm(pe, axis=1, keepdims=True)


class YOLOETracker:
    """BoT-SORT over PFDetection lists (one instance per independent sequence / variant)."""

    def __init__(self, tracker_yaml: str = "botsort.yaml", reid: bool = False, keep_untracked: bool = False):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_yaml)))
        if reid:
            cfg.with_reid, cfg.model = True, "auto"
        self.reid = bool(reid)
        self.tracker = BOTSORT(args=cfg)
        self.keep_untracked = keep_untracked

    def update(self, dets: list[PFDetection], image_rgb: np.ndarray) -> list[PFDetection]:
        """Sets track_id on each detection; like model.track(), detections without a track are dropped unless
        keep_untracked (then track_id = -1)."""
        from ultralytics.engine.results import Boxes
        h, w = image_rgb.shape[:2]
        data = np.array([[*d.bbox, d.conf, d.cls] for d in dets], np.float32).reshape(-1, 6)
        feats = np.stack([d.embedding for d in dets]) if (self.reid and dets) else None
        tracks = self.tracker.update(Boxes(data, (h, w)), np.ascontiguousarray(image_rgb[..., ::-1]), feats)
        for d in dets:
            d.track_id = -1
        for t in tracks:
            dets[int(t[-1])].track_id = int(t[4])
        return dets if self.keep_untracked else [d for d in dets if d.track_id >= 0]
