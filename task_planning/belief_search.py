"""B3, the detection-only baseline: where to search next for an object that is not where the memory has it, after
CMAR-search (ICRA 2026, arXiv 2610.30606, Sec. III-C and eq. 3). Beliefs change only through what the detector recognises.

Eq. 3, for each container i left (searched ones are blacklisted):
    S_i = alpha * D~_i + beta * P~_i + gamma * prod_{k != i} (1 - P_k),   alpha, beta, gamma = 0.4, 0.4, 0.2
    D~ = 1 - (D - Dmin) / (Dmax - Dmin),   P~ = (P - Pmin) / (Pmax - Pmin)
The remembered container is inspected before the others, as in the paper.

What differs from the paper: P is the language model's likelihood that the target is at the place (the paper takes the
SBERT cosine of the names, and its LLM ranks areas; room_0 is one area), D is the straight-line distance (the paper: A*).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)
ALPHA, BETA, GAMMA = 0.4, 0.4, 0.2

PRIOR_PROMPT = """You help a robot find an object that is not at its known place in a home. You get the object and the
places in the room. For every place give how likely the object is on, in or right beside it, from 0 (never) to 10 (very
likely), from what people usually do with such an object.
Answer with one line per place and nothing else:
place_id: number"""


def parse_likelihoods(text: str, ids: Iterable[str]) -> dict[str, float]:
    """{place: likelihood in [0, 1]}; a place the model left out gets 0."""
    ids = set(ids)
    out = {i: 0.0 for i in ids}
    for m in re.finditer(r"^\W*(.+?)\W*[:=]\s*(\d+(?:\.\d+)?)", text, re.MULTILINE):
        if m.group(1).strip() in ids:
            out[m.group(1).strip()] = min(float(m.group(2)), 10.0) / 10.0
    return out


def selection_scores(P: dict[str, float], D: dict[str, float]) -> dict[str, float]:
    """Eq. 3 over the places left. Equal values normalise to 1 (they do not tell the places apart)."""
    ids = sorted(P)
    p, d = np.array([P[i] for i in ids], float), np.array([D[i] for i in ids], float)
    unit = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.ones_like(x)
    Dn = 1 - unit(d) if d.max() > d.min() else np.ones_like(d)
    risk = np.array([np.prod(np.delete(1 - p, k)) for k in range(len(p))])
    return dict(zip(ids, (ALPHA * Dn + BETA * unit(p) + GAMMA * risk).tolist()))


def next_place(target: str, places: dict[str, dict], client, robot_xy=None) -> tuple[str, dict[str, float]]:
    """(the place to inspect, all scores). places: {id: {"class", "centroid"}}, searched ones already left out."""
    listing = "\n".join(f"{i} ({p['class']})" for i, p in sorted(places.items()))
    answer = client.generate(PRIOR_PROMPT, f"Object: {target}\nPlaces:\n{listing}", temperature=0.0)
    P = parse_likelihoods(answer, places)
    if not any(P.values()):
        logger.warning("no usable likelihoods in the answer; ranking by distance: %s", answer[:120])
    xy = np.zeros(2) if robot_xy is None else np.asarray(robot_xy[:2], float)
    D = {i: 0.0 if robot_xy is None else float(np.linalg.norm(np.asarray(p["centroid"][:2], float) - xy))
         for i, p in places.items()}
    S = selection_scores(P, D)
    return max(sorted(S), key=S.get), S
