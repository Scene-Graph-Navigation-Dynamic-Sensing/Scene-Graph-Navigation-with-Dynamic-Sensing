"""Search on when the target is not where the scene graph put it.

The scene graph is a memory, and things move between visits. When the robot
reaches the predicted place and does not see the target, it must not stop:

1. The visited id is marked "searched" in the room JSON
   (mark_searched()). Grounding runs again without that id, so the LLM
   falls through to the next instance of the class or, with no instance
   left, to prompts.py rule 3 (the most likely resting place).
2. At each place, the robot turns once in place, and the frames it sees are
   checked for the target (target_probs()): each detection crop is
   classified zero-shot against the target, the other classes of the scene
   graph and a fixed list of common indoor things (EXTRA_CLASSES), in
   NOVIC's CLIP space. A crop counts when the target wins with
   probability >= min_prob. The extra classes matter: an object the scene
   graph never named (a flower pot) would otherwise win as the target.
   When the memory holds instances of the target class, a crop must also
   look like one of them: in NOVIC's image space it must be nearer a target
   instance than any other node, by a margin (instance_match()). CLIP's text match alone
   calls lamp shades and flower pots "vase"; the remembered vase does not
   look like them.
3. Not found: every scene-graph node the camera saw during the turn
   (visible_nodes(): inside the image, in range, not hidden behind a nearer
   surface in the depth image) is searched too, not only the place visited.
   The next place is never one the robot has already looked at.
4. Found: the target's position is measured from the depth under its
   detections (localize()), and the robot walks to it.

scripts/verify_target.py runs steps 2-4 on recorded frames.
scripts/sim_go_to.sh --search N runs the loop in Isaac Sim.
"""
from __future__ import annotations

import copy
from typing import Iterable

import numpy as np

SEARCHED_NOTE = "searched: target not found here"

# Alternatives every crop is also scored against, besides the scene graph's
# own classes: things an indoor scene graph often leaves out. Without them a
# crop of an unnamed object can only be "the target" or a wrong class.
EXTRA_CLASSES = (
    "pot", "plant", "flower", "bowl", "cup", "mug", "bottle", "box", "basket", "bag", "book",
    "picture", "lamp", "pillow", "cushion", "blanket", "chair", "table", "sofa", "cabinet",
    "shelf", "wall", "floor", "ceiling", "window", "curtain", "door", "rug", "candle", "clock",
    "plate", "toy", "shoe", "person", "television", "laptop", "remote control", "towel",
)

# Left ZED camera of the sim Go2 in the robot base frame (x forward, y left,
# z up), metres: isaac-go2-ros2 go2/go2_sensors.py add_zed_camera()
# mount_translation (0.35, 0, 0.15) plus half the 0.12 m baseline.
def mark_searched(room_json: dict, searched_ids: Iterable[str]) -> dict:
    """Returns a copy of room_json with every searched id marked. A
    searched receptacle gets "searched": true. A searched object entry
    keeps its id and class but gets status SEARCHED_NOTE, so the LLM knows
    the robot looked there and the target was not there."""
    searched = set(searched_ids)
    room = copy.deepcopy(room_json)
    for rec_id, rec in room.items():
        if rec_id in searched:
            rec["searched"] = True
        for entry in rec.get("contains", []):
            if entry.get("id") in searched:
                entry["status"] = SEARCHED_NOTE
                entry.pop("last_seen_on", None)
    return room


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def target_probs(crop_embeddings: np.ndarray, class_text_embeddings: np.ndarray,
                 target_index: int = 0, logit_scale: float = 100.0) -> np.ndarray:
    """Zero-shot classification of each crop over the given classes (CLIP's
    softmax over scaled cosines). Returns, per crop, the target's
    probability, or 0 when another class scores higher than the target.

    crop_embeddings: (N, F) image embeddings. class_text_embeddings: (C, F)
    text embeddings of the class names, the target at target_index."""
    crops = np.asarray(crop_embeddings, dtype=np.float32)
    if crops.size == 0:
        return np.zeros(0, dtype=np.float32)
    logits = logit_scale * _unit(crops) @ _unit(class_text_embeddings).T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    wins = probs.argmax(axis=1) == target_index
    return np.where(wins, probs[:, target_index], 0.0).astype(np.float32)


def instance_match(crop_embeddings: np.ndarray, node_embeddings: np.ndarray, is_target: np.ndarray,
                   min_margin: float = 0.03) -> np.ndarray:
    """Per crop: does it look like one of the target's remembered instances?
    Its best cosine to a target node (node_embeddings (M, F), is_target (M,)
    bool) must beat its best cosine to any other node by min_margin. In
    Replica room_0 the real vase wins by 0.05-0.10 and a flower pot, nearest
    to the vase too, by under 0.01."""
    crops = np.asarray(crop_embeddings, dtype=np.float32)
    is_target = np.asarray(is_target, dtype=bool)
    if crops.size == 0:
        return np.zeros(0, dtype=bool)
    sims = _unit(crops) @ _unit(node_embeddings).T
    best_target = sims[:, is_target].max(axis=1) if is_target.any() else np.full(len(crops), -np.inf)
    best_other = sims[:, ~is_target].max(axis=1) if (~is_target).any() else np.full(len(crops), -np.inf)
    return best_target - best_other >= min_margin


def target_found(per_frame_probs: list[np.ndarray], min_prob: float = 0.5, min_frames: int = 2) -> bool:
    """True when at least min_frames frames have a crop with target
    probability >= min_prob. One frame is not enough: a single wrong crop
    must not end the search."""
    hits = sum(1 for p in per_frame_probs if len(p) and float(np.max(p)) >= min_prob)
    return hits >= min_frames


def candidate_classes(target: str, scene_classes: Iterable[str], extra: Iterable[str] = EXTRA_CLASSES) -> list[str]:
    """[target] + the other classes a crop is scored against. Classes that
    contain the target name or are contained in it ("coffee table" for
    "table") are left out: they would split the target's own probability."""
    t = target.strip().lower()
    others = set()
    for c in list(scene_classes) + list(extra):
        c = c.strip().lower()
        if c and c != t and t not in c and c not in t:
            others.add(c)
    return [t] + sorted(others)

