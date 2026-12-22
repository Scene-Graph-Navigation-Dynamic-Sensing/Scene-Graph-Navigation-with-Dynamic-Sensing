"""Per-frame pair scores -> scene-graph edges.

A pair's score for a relation is the best phrase of its group (sgn.relations.vocab.GROUPS) in a frame, averaged over the
frames that scored the pair. Then, with one threshold per relation (chosen on 3RScan validation scans,
RelateAnything3D's ra3d.eval.thresholds):
  near                   symmetric: max of both directions, kept once (s < o)
  on, mounted_on         one parent per subject: its best object, if above the threshold
  in                     every pair above the threshold
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .vocab import GROUPS

RELS = list(GROUPS)
UNIQUE_PARENT = {"on", "mounted_on"}


def pooled(sub, obj, scores, vocab) -> dict:
    """{(s, o): {relation: mean over the frames the pair was scored of its group's best phrase}}."""
    vocab = [str(v) for v in vocab]
    cols = {r: [i for i, v in enumerate(vocab) if v in g] for r, g in GROUPS.items()}
    acc, cnt = defaultdict(lambda: np.zeros(len(RELS))), defaultdict(int)
    sc = np.asarray(scores, np.float32).reshape(len(sub), -1)
    best = np.stack([sc[:, c].max(1) if c else np.zeros(len(sc)) for c in cols.values()], 1)
    for s, o, b in zip(sub, obj, best):
        if s == o:
            continue
        acc[(int(s), int(o))] += b
        cnt[(int(s), int(o))] += 1
    return {k: dict(zip(RELS, v / cnt[k])) for k, v in acc.items()}


def _undirected(pool: dict, rel: str) -> dict:
    best = defaultdict(float)
    for (s, o), v in pool.items():
        k = (min(s, o), max(s, o))
        best[k] = max(best[k], v[rel])
    return best


def edges(pool: dict, thr: dict) -> set:
    """{(s, relation, o)} from pooled scores and per-relation thresholds."""
    out = set()
    for rel in RELS:
        if rel not in thr:
            continue
        if rel == "near":
            out |= {(s, rel, o) for (s, o), v in _undirected(pool, rel).items() if v >= thr[rel]}
        elif rel in UNIQUE_PARENT:
            top = {}
            for (s, o), v in pool.items():
                if v[rel] >= thr[rel] and v[rel] > top.get(s, (None, -1))[1]:
                    top[s] = (o, v[rel])
            out |= {(s, rel, o) for s, (o, _) in top.items()}
        else:
            out |= {(s, rel, o) for (s, o), v in pool.items() if v[rel] >= thr[rel]}
    return out


def ranked(pool: dict, rel: str) -> list:
    """[(score, s, o)] of every scored pair for one relation (near: undirected)."""
    if rel == "near":
        return [(v, s, o) for (s, o), v in _undirected(pool, rel).items()]
    return [(v[rel], s, o) for (s, o), v in pool.items()]
