---
marp: true
title: Object relations in the 3D scene graph
paginate: true
---

<!--
Four slides. Each slide is one section between "---" lines; the
"Speaker notes" block under each is for the talk, not the slide.
Figures are in this folder (docs/presentation/). Renders with Marp
(VS Code "Marp for VS Code") or any Markdown viewer.
Kumarage R.V. (220343B) - FYP: Scene Graph Navigation with Dynamic Sensing
-->

# 1. Object relations in the scene graph: what was built

**Task:** add relations between objects to the 3D scene graph of a **Go2 robot that only navigates** (no grasping). The room may change **between visits**; it is static while the robot moves.

**Graph = hierarchy + mesh**, all from 3D geometry (1 cm voxels, floor at z = 0)

```mermaid
graph TD
  F[floor] -->|on| T[table]
  F -->|on| S[sofa]
  T -->|on| C[cup]
  T -->|on| L[lamp]
  S -->|on| P[cushion]
  T -. next to .- S
  W[(wall, RANSAC plane)] -. attached to .- PIC[picture]
  L -. above .- C
```

| Layer | Relations | How it is decided |
|---|---|---|
| **Hierarchy** (support tree, one parent each) | `on`, `inside`, `belong` (parts) | footprint overlap (alpha shape) + support top within 0.10 m below / 0.15 m into the base; **local top** under the object when the plain test fails; `inside` = 95% of points in the parent's hull |
| **Mesh** (side edges) | `next to`, `attached to`, `hanging on`, `above`, `leaning against` | gaps between footprints (0.30 m), contact with **wall planes** (RANSAC), flush-with-wall rule (80% of points within 0.15 m, ≥ 0.5 m tall), tilt + contact |

**What the planner (LLM) reads**: a room JSON with each object's relation, side edges and status (`task_planning/scene_memory.py`), real output on Infinigen ep001:

```json
"floor_0": {"contains": [
  {"id": "side table_0", "class": "side table", "relation": "on", "also": ["attached to wall_0 (wall)"]},
  {"id": "monitor_0", "class": "monitor", "relation": "support unknown", "also": ["above desk_0 (desk)"]},
  {"id": "window_1", "class": "window", "relation": "on", "also": ["attached to wall_6 (wall)"]}]},
"bookcase_0": {"contains": [{"id": "blackboard_0", "class": "blackboard", "relation": "on"}]}
```
After an update, entries also carry `"status": "stale"` and `"last_seen_on": "<old support>"`.

**Code:** `scene_graph/builder/dovsg_relations.py` (tree, next to) · `extra_relations.py` (walls, extra edges) · `relation_updates.py` (update rules) · `configs/pipeline.yaml` (`scene_graph:` thresholds)

<!--
Speaker notes:
- The base is DoVSG's support tree, reimplemented; I added contact checks, walls and typed side edges.
- Hierarchy answers "where is it" (the cup is on the table); the mesh adds context (next to the sofa, attached to the wall).
- Everything is geometric: fast, no training, and it updates cleanly. RelateAnything (a learned model) was evaluated, not put in the pipeline (slide 3).
-->

---

# 2. Keeping relations right when the room changes

Robot is navigation only, so changes happen **between visits**: objects are moved, removed, or go with their support. Carrying by the robot was dropped (no grasping).

```mermaid
graph LR
  M[Memory graph] --> G{Co-visibility gate<br/>per object: present / absent / deferred}
  N[New visit frames] --> G
  G -->|absent| A[Hungarian match:<br/>moved or removed]
  A -->|support removed| R[unseen children:<br/>removed, flagged inferred]
  A -->|support moved| GM[group move: children found on<br/>the support or within 0.3 m of their<br/>shifted spot keep their id]
  GM -->|not found| ST[stale: shifted with support,<br/>relation unknown, last_seen_on]
  ST -->|seen again| RE[re-placed by geometry]
```

| Rule | What it does |
|---|---|
| Removed support | unseen children removed with it, marked **inferred** |
| Moved support | children **move as a group** (`decide._group_moves`), or become **stale**, shifted with the support |
| Seen again | stale object re-placed, relation recomputed |
| Walls, ids | walls persist between updates; removed ids are retired, never reused |

**Benchmark with ground truth:** 6 Infinigen episodes (synthetic living room, exact depth and pose, a scene graph for every state). Events: move, remove, carry (table pushed with a lamp on it), **group remove** (table taken away with its lamp).

![Group remove in ep001](infinigen_group_remove.jpg)

![Update outcomes](infinigen_outcomes.png)

- **77% of changed objects were never in the memory graph** (small books and decorations, the side tables): perception decides the result, not the update rules.
- Where the object is in memory, our update beats DoVSG on carried objects: the lamp moved 0.31 m with its table, **id kept** (DoVSG: left in place + duplicate).
- Support parent after the update: covis 81% (of 85), DoVSG 79% (of 90); false changes 1 vs 0.

<!--
Speaker notes:
- The group rules are unit-tested (tests/unit/test_relation_updates.py, test_group_moves.py); in the episodes the side tables were not detected, so the lamps were judged directly.
- Pipeline: scripts/prepare_infinigen_episode.py -> run_infinigen_benchmark.sh -> score_infinigen_update.py -> summarize_infinigen.py.
- Bugs found and fixed on the way: a moved object treated as removed; covis failing on a linked output folder.
-->

---

# 3. Are the relations right? Human labels and real perception

**3RScan / 3DSSG (60 real scans, human-labelled relations)**: rules on ground-truth objects

![Support accuracy](support_accuracy.png)

| Improvement step | Effect |
|---|---|
| Dense surface sampling, wall-plane contact, scoring fixes | `attached to` precision 12% → 56% |
| **Flush-with-wall rule** (doors, windows, curtains on the floor) | `attached to` recall 10% → 18%, `hanging on` 19% → 30% (RelateAnything top-1: 14%, 20%); 0 contradictions |
| **Local-top support** (backrest / headboard hid the seat / mattress) | support 79.6% → **84.4%**; 27 objects fixed, 1 broken, **McNemar p = 2×10⁻⁷**, 95% CI +2.9 to +7.1 points; 19 scans better, 0 worse |

Extra edges vs 3DSSG: `attached to` 38 agree / 0 contradict; `above` 1 / 0 (114 pairs not annotated in 3DSSG).

**Replica (8 scenes, our real perception pipeline)**: same rules on ground-truth meshes vs on fused objects. No relation labels exist, so this measures **what perception costs**.

| | Result |
|---|---|
| Visible objects found | 222 / 348 (64%); 84 of the 126 misses are flat wall items (windows, plugs, blinds, vents, switches) |
| Support parent kept (of found) | 73% (69% with local top: more objects get a parent, some are fragments) |
| Wrong parents | 30 → 15 with local top (the cushions on sofas) |
| `next to` recall / precision | 49% / 54% |

**Learned model (RelateAnything):** 81.4% alone, 88.9% as a hybrid, but measured with ground-truth masks, needs a second GPU model, and cannot help objects that were never detected. Kept as an evaluated option; geometry stays the core.

<!--
Speaker notes:
- 3RScan answers "are the rules right" (human labels). Replica answers "how much survives real detection".
- Geometry alone now beats RelateAnything (84.4 vs 81.4).
- Code: evaluation/relations/prepare_3rscan.py, ra_predict.py, score_relations.py, replica_relations.py.
-->

---

# 4. Do relations help the robot find the goal?

**Goal grounding:** 98 queries generated from 3DSSG ("the pillow on the bed", "the picture attached to the wall"); the LLM (local qwen2.5:7b via Ollama) picks an object id from the room JSON **with names only** or **with relations**.

![Goal grounding](grounding.png)

- When the graph holds the relation, the right object is picked **53% → 71%**; overall 34% → 45%.
- When the graph lacks it, neither mode beats chance: gains are bounded by relation recall (slide 3).
- Prompt rule added: in "the X on the Y" the target is X, never Y (a 7B model often answered with the anchor).

**Summary**

| Question | Answer |
|---|---|
| Relations right? | 84.4% support parents on human labels; `attached to` precision 100% on annotated pairs |
| Survive real perception? | 64% of objects found, 69-73% of those keep their support |
| Survive scene changes? | group rules + stale marking; beats DoVSG on carried objects; limited by detection |
| Help navigation? | right goal object 53% → 71% when the relation is in the graph |

**Limits:** small objects and flat wall items are missed; split objects (a sofa in 3-5 pieces); `above` is weak; grounding tested with a 7B model.

**Next:** Go2 demo with the relation-aware planner (Isaac Sim) · held-out 3RScan check of the support fix · better small-object detection · optional geometry + RelateAnything hybrid stage.

<!--
Speaker notes:
- Grounding: evaluation/grounding/ground_3rscan.py --backend ollama; reports in /mnt/ravindu/rvk_HDD/Ravindu/grounding_runs/.
- Full write-up: docs/relations_evaluation.md; design: docs/relation_updates_design.md.
- Branch feat/obj-relation.
-->
