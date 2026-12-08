# M2 track head — first results

Setup: plain DINOv3 ViT-S+ at 672 px, tokens = grid + mask_mean (6528-d), GT masks, every 3rd frame.
Train living_room_s0 ep000–003, val ep004–005, test house_s7003_ep000. One on-policy round.
Rule threshold chosen on val (0.3). "GT assignments" = true identities, only the memory logic runs (upper bound).

IDF1 / ID switches / tracks (objects: 31 living room, 218 house)

| method | ep004 (val) | ep005 (val) | house (test) |
|---|---|---|---|
| rule | 0.904 / 23 / 40 | 0.897 / 22 / 39 | **0.910** / 120 / 233 |
| head, raw tokens | **0.982** / 7 / 34 | **0.996** / 4 / 34 | 0.588 / 235 / 120 |
| head, raw tokens + 1 m gate at test only | 0.945 / 17 / 35 | – | 0.842 / 150 / 205 |
| head, cues only, gate 1 m | 0.970 / 14 / 36 | 0.980 / 14 / 35 | 0.852 / 170 / 229 |
| head, token dropout 0.5, gate 1 m | 0.947 / 15 / 39 | 0.955 / 13 / 37 | 0.875 / 129 / 250 |
| GT assignments | 0.999 / 2 / 33 | 0.999 / 2 / 33 | 0.994 / 33 / 251 |

House, moved kept / removed dormant / false dormant: rule 0.4 / 1.0 / 123, best head (dropout) 0.2 / 1.0 / 115,
GT assignments 1.0 / 1.0 / 106.

Findings
- All training and validation episodes are the same room (31 objects), so val overstates the head; it memorises
  those objects. On the house the raw-token head merges different objects (97 of 120 tracks mixed).
- Restricting the head to similarity/geometry cues or dropping tokens narrows the gap but none beats the rule
  on the house yet. More rooms of labelled episodes are the main need.
- False dormancy is high even with GT assignments (106 on the house): the visibility rule needs the presence check.
- Moved objects lose their track in every learned/rule variant (0.2–0.4 kept vs 1.0 possible).

# M2 round 2 — vertex model, shape cues, rule v1, comparison-only head

Changes: each memory object keeps a fixed K-vertex model refined over frames (vertex_model.py; replaces the dense
points), new cues (one-direction relative shape fit, turn-aligned fit for dormant candidates, vertex-outline IoU),
rule v1 (shape-aware "same place" + strict location-free revival of dormant objects), and a "pair" head that only sees
comparisons of two tokens (16 per-cell cosines, mask-mean cosine, 64-d |diff|/product of a fixed PCA), not tokens.
Same split, thresholds chosen on val.

IDF1 / ID switches / tracks

| method | K | ep004 (val) | ep005 (val) | house (test) |
|---|---|---|---|---|
| rule (round 1, dense points) | – | 0.904 / 23 / 40 | 0.897 / 22 / 39 | 0.910 / 120 / 233 |
| rule v0 | 32 | 0.885 / 32 / 45 | 0.851 / 34 / 45 | 0.901 / 151 / 240 |
| rule v0 | 64 | 0.890 / 29 / 43 | 0.841 / 30 / 44 | 0.907 / 149 / 239 |
| **rule v1** | **32** | 0.942 / 17 / 40 | 0.921 / 12 / 37 | **0.948 / 84 / 263** |
| rule v1 | 64 | 0.913 / 20 / 41 | 0.925 / 16 / 39 | 0.932 / 77 / 261 |
| pair head | 32 | 0.953 / 35 / 41 | 0.972 / 25 / 37 | 0.754 / 647 / 279 |
| pair head | 64 | 0.896 / 36 / 43 | 0.967 / 37 / 37 | 0.606 / 1298 / 404 |
| GT assignments | 32 | 0.999 / 2 / 33 | 0.999 / 2 / 33 | 0.994 / 33 / 251 |

House objects: 218. Moved kept on the house: rule v0 0.4, rule v1 0.0, head 0.0, GT 1.0. Removed dormant: rules 1.0.
False dormant (house): rule v1 112, GT 107.

Findings
- Rule v1 with 32 vertices is the best tracker on the unseen house: 0.948 IDF1 and 84 ID switches, against 0.910 / 120
  for the round-1 rule. The gain comes from the shape fit: large objects seen as a sliver have a far-off centroid but
  their points fit on the stored vertex model, so they are no longer split.
- 64 vertices is not better than 32 (house 0.932 vs 0.948) and doubles the cost.
- The comparison-only head still does not transfer to the house (0.754), and is worse than the round-1 token-dropout
  head there (0.875). With one training room the learned head is not usable yet; the rule is.
- Moved objects: none of the methods revive them. In these episodes they are small books/decorations whose appearance
  similarity to their own memory after the move (0.56–0.62) is no higher than to unrelated objects.
  Next idea: treat "an object disappears + a compatible one appears soon after" as a move and merge the two tracks.
- Diagnostics: checks/cue_diag.py (per-cue AUROC, right vs wrong pairs), checks/error_types.py (mistakes by type).

# M2 round 3 — house_s7003_v2_ep000 (larger moved objects) and track merging

New episode: same house scene, 2866 frames (956 sampled), 117 objects, 13 moves (laptop, fruit bowl, vase x2,
potted plant, chairs x2, books, bottles), 2 removals. Thresholds from val (0.3), K = 32.

| method | living ep004 | living ep005 | house | house v2 |
|---|---|---|---|---|
| rule v0 | 0.885 | 0.851 | 0.901 | 0.860 / 139 sw |
| rule v1 | 0.942 | 0.921 | **0.948** | **0.930 / 87 sw** |
| rule v1 + merge | 0.944 | 0.912 | 0.863 | 0.871 / 98 sw |
| GT assignments | 0.999 | 0.999 | 0.994 | 0.999 / 8 sw |

Moved kept on house v2 (11 moved objects seen): rule v0, v1, v1+merge all 0.0; GT 1.0.

Why moved objects are lost (checks/moved_diag.py): when a moved object reappears, its original node is almost always
still confirmed (r = 1): the camera has not gone back to the old place, so nothing marked it missing and dormant-only
revival never applies. Its appearance similarity to its own memory is 0.52-0.79; the aligned shape fit is good
(0.44-0.62) when computed.

Track merging (tracker.merge_moved, off by default): when a node goes dormant, compare it with tracks born after it was
last seen; when a track is confirmed, compare it with dormant nodes last seen before it was born; merge the best pair
that passes appearance >= 0.5, aligned fit <= 0.8, size difference <= 0.8. Result (checks/merge_diag.py): 24 merges on
house v2, 0 right. The merged pairs are other instances of the same kind (books with books, vase with vase, bottle with
bottle) with the same cue ranges as true moved pairs, and most of the dormant nodes involved were falsely dormant
(the object was still there). With these cues, a moved object cannot be told from another object of its kind, so
merging only adds errors.
What it needs: fewer false dormancy events (presence check), and an appearance embedding that separates instances of
the same kind across viewpoints (current same-object cosine after a move 0.5-0.8, overlapping other instances).
