"""The relation vocabulary: 3DSSG predicates, the phrase the text encoder sees for each, and groups.

3DSSG also labels comparisons (left / right / bigger than / same color ...). Those are
view-dependent or not relations between the pair, so they are left out: a pair that has
only such labels counts as unlabelled, not as a negative.
"""
from __future__ import annotations

# 3DSSG label -> phrase given to RelateAnything's text student (as main's ra_predict.py)
PHRASE = {
    "standing on": "standing on", "lying on": "lying on", "supported by": "supported by",
    "inside": "inside", "lying in": "lying in", "standing in": "standing in",
    "hanging on": "hanging on", "hanging in": "hanging in", "attached to": "attached to",
    "leaning against": "leaning against", "part of": "part of", "build in": "built into",
    "connected to": "connected to", "cover": "covering", "belonging to": "belonging to",
    "close by": "close by",
}
LABELS = list(PHRASE)                    # training / evaluation vocabulary, in 3DSSG words
PHRASES = [PHRASE[x] for x in LABELS]    # what the model scores
INDEX = {x: i for i, x in enumerate(LABELS)}
SYMMETRIC = {"close by", "connected to"}

ON = {"standing on", "lying on", "supported by"}          # support from below (support-parent table)
IN = {"inside", "lying in", "standing in"}
STRUCT = {"floor", "wall", "ceiling"}

# main's evaluation/relations/ra_predict.py vocabulary (20 phrases with layout distractors),
# kept to reproduce its numbers for the original model.
MAIN_VOCAB = ["standing on", "lying on", "supported by", "on", "inside", "lying in", "standing in",
              "hanging on", "hanging in", "attached to", "leaning against", "part of", "built into",
              "connected to", "covering", "next to", "in front of", "behind", "to the left of",
              "to the right of"]
