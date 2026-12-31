"""Recognition-free change hypotheses in the planner's memory (docs/research_plan_unrecognised_changes.md, M4-M6).

run_covis_update.py --set hypotheses=true writes <scene>_hypotheses.json next to the scene graph:
  anonymous  something the detector never named is here (memory geometry no object owns)
  vanished   such a thing was here and the new visit saw through its place
  appeared   new geometry no new-video detection explains

This module turns them into
  M4  memory entries the planner can name and walk to (id, class "unknown object", centroid, support, P);
  M5  a compact, change-centric prompt: receptacles with counts, the objects relevant to the command, and the
      changes since the last visit, one line each, instead of the whole indented room JSON;
  M6  a ranking of places to search for a target: named instances, hypotheses that fit the target's size, and the
      target's likely receptacles, scored P x semantic match x size fit / (1 + distance).

Pure functions; the planner and the evaluation (evaluation/dynamic/eval_search_ranking.py) call them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

UNKNOWN_CLASS = "unknown object"

# Typical largest dimension (m) per class: the size prior a hypothesis is compared with. An LLM can fill classes
# that are missing (size_prior(..., extra=...)); DEFAULT_SIZE_M is used otherwise.
SIZE_PRIOR_M = {
    "cup": 0.10, "mug": 0.10, "glass": 0.12, "wine glass": 0.2, "bottle": 0.25, "can": 0.12, "bowl": 0.18,
    "plate": 0.25, "book": 0.24, "books": 0.3, "remote control": 0.18, "phone": 0.15, "cell phone": 0.15,
    "keys": 0.08, "decoration": 0.18, "vase": 0.3, "jar": 0.18, "candle": 0.12, "clock": 0.3, "toy": 0.2,
    "plant": 0.45, "potted plant": 0.5, "laptop": 0.35, "box": 0.35, "basket": 0.4, "bag": 0.4, "backpack": 0.45,
    "shoe": 0.3, "pillow": 0.5, "cushion": 0.45, "towel": 0.5, "lamp": 0.55, "desk lamp": 0.45, "picture": 0.5,
    "monitor": 0.6, "tv": 1.0, "television": 1.0, "chair": 0.9, "stool": 0.5, "side table": 0.6, "table": 1.2,
    "iron": 0.3, "kettle": 0.25,
}
DEFAULT_SIZE_M = 0.3

# How much a kind of hypothesis counts as a place to search. Something that appeared since the last visit is where a
# moved object most likely went; an anonymous thing was already there at the memory visit (it can still be a
# target the detector never named, so it is not zero).
KIND_WEIGHT = {"appeared": 1.0, "anonymous": 0.25}


# ─── M4: load ───

def hypotheses_path(scene_graph_path: Path) -> Path:
    p = Path(scene_graph_path)
    return p.with_name(f"{p.stem}_hypotheses.json")


def load_hypotheses(scene_graph_path: Path, kinds: Iterable[str] = ("anonymous", "vanished", "appeared")) -> list[dict]:
    """The scene's hypotheses (empty when it has none), only the given kinds."""
    path = hypotheses_path(scene_graph_path)
    if not path.exists():
        return []
    keep = set(kinds)
    return [h for h in json.loads(path.read_text()).get("hypotheses", []) if h["kind"] in keep]


def as_nodes(hypotheses: list[dict], min_P_present: float = 0.3) -> dict[str, dict]:
    """Navigable memory entries: {id: {"class", "centroid", "support", "P", "kind", "size_m"}}. A vanished thing is
    no place to go; an anonymous one the evidence calls very unlikely (P < min_P_present) is left out too."""
    out = {}
    for h in hypotheses:
        if h["kind"] == "vanished" or (h.get("P") is not None and h["P"] < min_P_present):
            continue
        out[h["id"]] = {"class": UNKNOWN_CLASS, "centroid": h["centroid"], "support": h.get("support") or "floor_0",
                        "P": h.get("P", 0.5), "kind": h["kind"], "size_m": h["size_m"]}
    return out


LOOKS_LIKE = 0.15    # a region's picture score (region_pictures.py) from which it says something about the target


def first_region(target: str, left: dict[str, dict], robot_xy=None, scores: dict[str, float] | None = None) -> str:
    """The appeared region to visit first: the one whose pictures look most like the target when one does (scores), else
    the best by size, P and distance."""
    seen = {k: (scores or {}).get(k, 0.0) for k in left}
    best = max(seen, key=seen.get)
    return best if seen[best] >= LOOKS_LIKE else rank_candidates(target, {}, left, robot_xy)[0]["id"]


def vanished_places(hypotheses: list[dict], max_P: float = 0.3) -> list[dict]:
    """Places the new visit saw through, where something the memory held is now gone: [{"centroid", "size_m", "P"}]
    for each vanished hypothesis (or anonymous one judged absent) with P < max_P. rank_candidates uses them to
    stop sending the robot to a remembered object that is no longer there."""
    return [{"id": h["id"], "centroid": h["centroid"], "size_m": h.get("size_m", 0.0), "P": h.get("P") or 0.0}
            for h in hypotheses if h["kind"] == "vanished" and (h.get("P") or 0.0) < max_P]


def fresh_ids(dynamism_path: Path) -> set[str]:
    """Named objects the last visit saw (outcome present or moved, from covis's <scene>_dynamism.json): fresh
    evidence that their place in the graph is current, so a vanished place next to them is something else."""
    path = Path(dynamism_path)
    if not path.exists():
        return set()
    d = json.loads(path.read_text())
    t = max((v.get("t_days", 0.0) for v in d.get("visits", [])), default=None)
    out = set()
    for i, o in d.get("objects", {}).items():
        h = o.get("history") or []
        if h and h[-1].get("outcome") in ("present", "moved") and (t is None or h[-1].get("t") == t):
            out.add(i)
    return out


def add_to_room_json(room_json: dict, nodes: dict[str, dict], root_id: str = "floor_0") -> dict:
    """room_json with each as_nodes() entry listed in its support's "contains" (the root when the support is not
    a receptacle there): {"id", "class": "unknown object", "relation": "on", "status": ...}. Returns a new dict."""
    room = {k: {**v, "contains": list(v.get("contains", []))} for k, v in room_json.items()}
    known = {e["id"] for v in room.values() for e in v.get("contains", [])} | set(room)
    for i, n in nodes.items():
        parent = n["support"] if n["support"] in known else root_id
        what = ("appeared since the last visit" if n["kind"] == "appeared" else "seen, never recognised")
        entry = {"id": i, "class": UNKNOWN_CLASS, "relation": "on",
                 "status": f"unnamed, {what}, ~{n['size_m']:.2f} m, P {n['P']:.2f}"}
        room.setdefault(parent, {"class": "?", "contains": []})["contains"].append(entry)
    return room


# ─── M5: compact, change-centric prompt ───

def _line(entry: dict, parent: str, parent_class: str | None = None, holds: list[str] = ()) -> str:
    where = f"{parent} ({parent_class})" if parent_class and parent_class != "?" else parent
    bits = [f"{entry['id']} ({entry['class']})", f"{entry.get('relation', 'on')} {where}"]
    bits += entry.get("also", [])
    if holds:                                           # what rests on it: the relation seen from its side
        bits.append("holds " + ", ".join(holds))
    if entry.get("status"):
        bits.append(entry["status"] + (f", last seen on {entry['last_seen_on']}" if entry.get("last_seen_on") else ""))
    return " | ".join(bits)


def compact_prompt(room_json: dict, relevant: Iterable[str] | None = None, hypotheses: list[dict] = (),
                   max_objects: int = 25) -> str:
    """The room for the LLM in a few lines.

    RECEPTACLES  every receptacle once, with its class and how many things it holds
    OBJECTS      the relevant ones (e.g. top-k by get_yoloe_similarity to the command) with relation (to the
                 support, named with its class), side relations, what it holds itself, and status; all objects when
                 relevant is None (up to max_objects)
    CHANGES      the hypotheses: what appeared, what an unnamed thing's disappearance, what unnamed things are where
    """
    rel = None if relevant is None else set(relevant)
    recs, objs = [], []
    holds = {rec_id: [f"{e['id']} ({e.get('class', '?')})" for e in rec.get("contains", [])]
             for rec_id, rec in room_json.items()}
    for rec_id, rec in room_json.items():
        n = len(rec.get("contains", []))
        recs.append(f"{rec_id} ({rec.get('class', '?')}): {n} item{'s' if n != 1 else ''}"
                    + (" [searched]" if rec.get("searched") else ""))
        for e in rec.get("contains", []):
            if rel is None or e["id"] in rel:
                objs.append(_line(e, rec_id, rec.get("class"), holds.get(e["id"], [])))
    lines = ["RECEPTACLES:"] + [f"- {r}" for r in recs]
    lines += ["OBJECTS:"] + [f"- {o}" for o in objs[:max_objects]]
    if len(objs) > max_objects:
        lines.append(f"- ... {len(objs) - max_objects} more not shown")
    ch = []
    for h in hypotheses:
        where = h.get("support") or "floor_0"
        P = f"P {h['P']:.2f}" if h.get("P") is not None else "P ?"
        if h["kind"] == "appeared":
            ch.append(f"{h['id']}: an unnamed object (~{h['size_m']:.2f} m) appeared on {where} ({P})")
        elif h["kind"] == "vanished":
            ch.append(f"an unnamed object (~{h['size_m']:.2f} m) on {where} is gone ({P} still there)")
        else:
            ch.append(f"{h['id']}: an unnamed object (~{h['size_m']:.2f} m) on {where} ({P})")
    if ch:
        lines += ["CHANGES AND UNNAMED THINGS:"] + [f"- {c}" for c in ch]
    return "\n".join(lines)


def relevant_ids(scores: dict[str, float | None], k: int = 10, min_score: float | None = None) -> list[str]:
    """The k ids with the best similarity scores (None scores last), optionally only those >= min_score."""
    ranked = sorted(scores.items(), key=lambda kv: (kv[1] is None, -(kv[1] or 0.0)))
    return [i for i, s in ranked[:k] if min_score is None or (s is not None and s >= min_score)]


def token_estimate(text: str) -> int:
    """~4 characters per token, as used for the Room JSON measurements in the plan."""
    return len(text) // 4


# ─── M6: where to search ───

def size_prior(target: str, extra: dict | None = None) -> float:
    t = target.strip().lower()
    table = {**SIZE_PRIOR_M, **(extra or {})}
    if t in table:
        return table[t]
    for k, v in table.items():           # "white mug" -> mug
        if k in t.split() or t.endswith(" " + k):
            return v
    return DEFAULT_SIZE_M


def size_fit(size_m: float, prior_m: float, tolerance: float = 0.7) -> float:
    """1 when the sizes match, falling off with the log ratio: a thing twice or half the size scores ~0.37 at the
    default tolerance."""
    if size_m <= 0 or prior_m <= 0:
        return 0.5
    return float(math.exp(-(math.log(size_m / prior_m) / tolerance) ** 2))


def _singular(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def class_match(target: str, cls: str) -> float:
    t = " ".join(_singular(w) for w in target.strip().lower().split())
    c = " ".join(_singular(w) for w in cls.strip().lower().split())
    if c == t or c in t.split() or t in c.split() or (c and (t.endswith(" " + c) or c.endswith(" " + t))):
        return 1.0
    return 0.0


def rank_candidates(target: str, named: dict[str, dict], hypotheses: dict[str, dict], robot_xy=None,
                    similarity: Callable[[list[str]], dict] | None = None, receptacle_prior: dict | None = None,
                    searched: Iterable[str] = (), size_extra: dict | None = None, distance_scale_m: float = 5.0,
                    unknown_semantic: float = 0.5, kind_weight: dict | None = None,
                    vanished: list[dict] = (), vanish_radius_m: float = 0.3, vanish_floor: float = 0.05,
                    fresh: Iterable[str] = ()) -> list[dict]:
    """Places to search for `target`, best first.

    named:       {id: {"class", "centroid", "P" (optional, default 1)}} the scene graph's objects
    hypotheses:  as_nodes() output
    similarity:  ids -> {id: cosine or None} (get_yoloe_similarity bound to the query); None: class match only
    receptacle_prior: {receptacle id: probability the target is there} from the LLM (rule 3); a receptacle's score is
                 that probability, and an appeared / anonymous thing on it gets it as a bonus
    Score = P x semantic x size fit x support bonus x kind weight / (1 + distance / distance_scale_m). Named objects
    have size fit 1 and weight 1 (their class says what they are); hypotheses have semantic `unknown_semantic` unless
    similarity scores them, and the KIND_WEIGHT of their kind.
    vanished:    vanished_places() output: a named candidate within max(vanish_radius_m, half the region's size) of
                 a place the new visit saw through is probably the stale memory of something that has gone; its score
                 is multiplied by that place's P (at least vanish_floor), so it is searched last, not never. Objects
                 in `fresh` (fresh_ids(): seen this visit, or moved by covis to where it saw them) are never demoted."""
    kw = {**KIND_WEIGHT, **(kind_weight or {})}
    done = set(searched)
    prior = size_prior(target, size_extra)
    sims = similarity(list(named) + list(hypotheses)) if similarity else {}
    rp = receptacle_prior or {}
    out = []

    def dist(c):
        if robot_xy is None:
            return 0.0
        return float(np.linalg.norm(np.asarray(c[:2], float) - np.asarray(robot_xy[:2], float)))

    fresh_set = set(fresh)

    def stale(c):
        c = np.asarray(c, float)
        near = [v for v in vanished
                if np.linalg.norm(np.asarray(v["centroid"], float) - c) <= max(vanish_radius_m, 0.5 * v["size_m"])]
        return min(near, key=lambda v: v["P"]) if near else None

    for i, n in named.items():
        if i in done:
            continue
        sem = class_match(target, n["class"])
        if sem == 0.0 and sims.get(i) is not None:
            sem = max(0.0, float(sims[i]))           # a renamed or unusual instance can still look like the target
        if sem == 0.0 and i not in rp:
            continue
        s = n.get("P", 1.0) * max(sem, rp.get(i, 0.0)) / (1 + dist(n["centroid"]) / distance_scale_m)
        # a receptacle under a vanished thing is still there; an object seen this visit is where the graph says
        gone = stale(n["centroid"]) if sem > 0 and i not in fresh_set else None
        if gone is not None:
            s *= max(gone["P"], vanish_floor)
        out.append({"id": i, "kind": "named" if sem > 0 else "receptacle", "class": n["class"], "score": s,
                    "centroid": n["centroid"], **({"seen_gone": gone["id"]} if gone is not None else {})})
    for i, h in hypotheses.items():
        if i in done:
            continue
        sem = sims.get(i)
        sem = unknown_semantic if sem is None else max(0.0, float(sem))
        bonus = 1.0 + rp.get(h.get("support"), 0.0)
        # an appeared region is only the part of the thing that is new space (a pushed lamp: a sliver), so its size
        # is a lower bound: too big counts against it, too small does not
        size = max(h["size_m"], prior) if h["kind"] == "appeared" else h["size_m"]
        s = (h.get("P", 0.5) * sem * size_fit(size, prior) * bonus * kw.get(h["kind"], 1.0)
             / (1 + dist(h["centroid"]) / distance_scale_m))
        out.append({"id": i, "kind": h["kind"], "class": UNKNOWN_CLASS, "score": s, "centroid": h["centroid"]})
    out.sort(key=lambda c: -c["score"])
    return out
