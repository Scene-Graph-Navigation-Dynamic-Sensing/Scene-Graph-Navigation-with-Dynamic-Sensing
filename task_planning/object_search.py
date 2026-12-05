"""Search on when the target is not where the scene graph put it.

The scene graph is a memory, and things move between visits. When the robot
reaches the predicted place and does not see the target, it must not stop:

1. The visited id is marked "searched" in the room JSON
   (mark_searched()). Grounding runs again without that id, so the LLM
   falls through to the next instance of the class or, with no instance
   left, to prompts.py rule 3 (the most likely resting place).
2. At each place, the frames the robot sees are checked for the target
   (target_probs()): each detection crop is classified zero-shot against
   the target and the other classes of the scene graph, in NOVIC's CLIP
   space. A crop counts when the target wins with probability >= min_prob.

scripts/verify_target.py runs step 2 on recorded frames.
scripts/sim_go_to.sh --search N runs the loop in Isaac Sim.
"""
from __future__ import annotations

import copy
from typing import Iterable

import numpy as np

SEARCHED_NOTE = "searched: target not found here"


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


def target_found(per_frame_probs: list[np.ndarray], min_prob: float = 0.5, min_frames: int = 2) -> bool:
    """True when at least min_frames frames have a crop with target
    probability >= min_prob. One frame is not enough: a single wrong crop
    must not end the search."""
    hits = sum(1 for p in per_frame_probs if len(p) and float(np.max(p)) >= min_prob)
    return hits >= min_frames
