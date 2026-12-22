"""The relation vocabulary: 3DSSG predicates, the phrase RelateAnything's text encoder sees for each, and groups.

3DSSG also labels comparisons (left / right / bigger than / same colour ...). Those depend on the viewpoint or are
not relations between the pair, so they are left out: a pair with only such labels counts as unlabelled, not as a
negative.
"""
from __future__ import annotations

# 3DSSG label -> phrase scored by the model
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
TO_LABEL = {v: k for k, v in PHRASE.items()}
SYMMETRIC = {"close by", "connected to"}

ON = {"standing on", "lying on", "supported by"}          # support from below
IN = {"inside", "lying in", "standing in"}
STRUCT = {"floor", "wall", "ceiling"}

# A 20-phrase vocabulary for the original RelateAnything model (3DSSG phrases plus "on", "next to" and layout
# distractors). The original model was never trained on 3DSSG, so it gets the plain phrases too.
ORIGINAL_VOCAB = ["standing on", "lying on", "supported by", "on", "inside", "lying in", "standing in",
                  "hanging on", "hanging in", "attached to", "leaning against", "part of", "built into",
                  "connected to", "covering", "next to", "in front of", "behind", "to the left of",
                  "to the right of"]

# Scene-graph relations as groups of phrases (both vocabularies): what sgn.relations.graph turns scores into.
GROUPS = {
    "on": {"standing on", "lying on", "supported by", "on"},
    "in": {"inside", "lying in", "standing in", "hanging in"},
    "mounted_on": {"attached to", "hanging on"},
    "near": {"close by", "next to"},
}
