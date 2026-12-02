# Object relations in 3D scene graphs: literature review and proposed method

Date: 2026-11-30. Task: design a method that adds relations between objects to
this pipeline's scene graph. This document reviews what has been published,
compares it with what the pipeline does now, and proposes a method.

Numbers marked *(paper claim)* are copied from abstracts or search snippets and
have not been checked against the papers' result tables. Read the tables before
quoting any number in a report.

## 1. Where the pipeline stands

`scene_graph/builder/dovsg_relations.py` derives all relations from 3D geometry
in a gravity-aligned frame (z up, floor at z = 0):

| Relation | Kind | Rule (short) |
|---|---|---|
| `on` | tree edge | footprint overlap > 10%, supporter lower, contact gap −10 cm … +15 cm |
| `inside` | tree edge | ≥ 95% of points in the parent's convex hull, base > 15 cm below parent top |
| `belongs` | tree edge | child named with a part noun; attached to the object it touches most |
| `next_to` | lateral edge | same parent, footprints ≤ 30 cm apart, height ranges overlap ≥ 50% |

Limits:

- Only support, containment, part-of and adjacency. No `hanging on`,
  `attached to`, `leaning against`, `above`/`below`, `in front of`/`behind`,
  and no functional relations (switch *controls* lamp, knob *opens* drawer).
- One parent per object: an object cannot hold two relations at once.
- Wall, floor and ceiling are dropped as stuff, so nothing can be attached to a wall.
- The planner (`task_planning/scene_memory.py`) only sees parent → children
  "contains". It never sees the relation type or `next_to`.

An evaluation harness already exists in `evaluation/relations/`. It runs the
geometric rules and RelateAnything (`maelic/relsgg-vits16plus`) on 3RScan with
ground-truth objects and scores both against 3DSSG. It also scores two hybrids
(geometry first, RelateAnything when geometry says "support unknown" or when
RelateAnything is confident). The report is in the shared
`results/relations_3dssg/report_relsgg-vits16plus.md` and should be read before
the method below is fixed.

## 2. Families of methods

### 2.1 Rule-based geometry (what we have)

DoVSG, and the metric edges in BBQ. Cheap, fast, explainable and stable under
dynamic updates. Brittle near thresholds. Cannot express semantic or functional
relations. BBQ ([arXiv 2406.07113](https://arxiv.org/abs/2406.07113)) shows the
practical split: metric edges (distances, relative positions) are "cheap" and
good for multi-hop spatial reasoning. View-dependent relations ("left of",
"in front of") are worked out at query time by an LLM from object positions and
the user's viewpoint, not stored in the graph.

### 2.2 Closed-vocabulary learned 3D predictors

Trained on 3DSSG (160 object classes, 26–27 predicates):

- **3DSSG / SGPN**: the original GNN over point-cloud object pairs.
- **SceneGraphFusion** ([arXiv 2103.14898](https://arxiv.org/abs/2103.14898)): incremental, RGB-D, fuses
  per-submap predictions online; *(paper claim)* runs at 35 Hz.
- **MonoSSG** ([CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Wu_Incremental_3D_Semantic_Scene_Graph_Prediction_From_RGB_Sequences_CVPR_2023_paper.pdf)): the same idea from **RGB only** with a sparse
  SLAM map. This is closest to our input (RGB video). Code is in
  [ShunChengWu/3DSSG](https://www.github.com/ShunChengWu/3DSSG) together with IMP, VGfM, 3DSSG and SGFN baselines.
- **VL-SAT** ([arXiv 2303.14408](https://arxiv.org/abs/2303.14408)): trains a 3D model with a CLIP-aligned
  2D+language oracle; only point clouds at test time. Main gain is on
  long-tail predicates.
- **Renz et al. 2025** ([arXiv 2509.11895](https://arxiv.org/html/2509.11895v1)): incremental prediction with prior
  observations in message passing.
- **Object-centric representation learning** ([arXiv 2510.04714](https://arxiv.org/pdf/2510.04714)):
  better object features lead to better predicates.

Verdict for us: a fixed vocabulary of 27 predicates clashes with NOVIC's
open-vocabulary names. Training also needs 3RScan-style data. These are useful
as **baselines** and for evaluation protocol (R@k, mR@k on 3DSSG), not as the
method.

### 2.3 Open-vocabulary, foundation-model relations

- **ConceptGraphs** ([arXiv 2309.16650](https://arxiv.org/abs/2309.16650)): candidate pairs from
  geometric proximity (a minimum spanning tree over overlapping objects), then an LLM labels
  each edge from object captions. The edges are generated only after the whole
  sequence, so the method is not incremental.
- **Open3DSG** ([arXiv 2402.12259](https://arxiv.org/abs/2402.12259)): distils 2D VLM
  (InstructBLIP) features into a 3D GNN, then decodes the predicate generatively
  with an LLM. Notes that CLIP alone is poor for relations, because CLIP
  embeds images, not pairs. Needs depth / mesh and instance segmentation.
- **RelationField** ([CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Koch_RelationField_Relate_Anything_in_Radiance_Fields_CVPR_2025_paper.html)): relations queried from
  a radiance field; *(paper claim)* new state of the art on 3DSSG. Needs a NeRF
  per scene, so it doesn't fit a streaming pipeline.
- **OpenFunGraph** ([CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Open-Vocabulary_Functional_3D_Scene_Graphs_for_Real-World_Indoor_Spaces_CVPR_2025_paper.html)): **functional**
  edges (a knob opens a drawer, a switch turns on a lamp). VLM detects and describes nodes and
  interactive parts, an LLM infers the functional edges. *(paper claim)* beats
  adapted Open3DSG and ConceptGraphs on SceneFun3D / FunGraph3D.
- **OSU-3DSG, "Open-World 3D Scene Graph Generation for Retrieval-Augmented
  Reasoning"** ([AAAI 2026, arXiv 2511.05894](https://arxiv.org/abs/2511.05894)): zero-shot,
  a VLM proposes top-5 predicates per pair. *(paper claim)* predicate R@1 0.95
  vs 0.81 for Open3DSG and 0.61 for BBQ; relationship R@1 0.78 vs 0.70 / 0.68.
  Evaluated on 3DSSG and Replica, the same datasets this project uses.
- **RelateAnything** ([arXiv 2609.12552](https://arxiv.org/pdf/2609.12552), [model cards](https://huggingface.co/maelic/relsgg-vits16)):
  53M-parameter 2D model; image plus regions in, scores for any predicate
  vocabulary given as strings; *(paper claim)* 20 ms/frame. Object classes are
  not an input. Already in our harness.
- **GEODE** (CVPR 2026 Findings) and a reported **GHOST** ([arXiv 2610.16455](https://arxiv.org/abs/2610.16455)):
  geometry-constrained diffusion over nodes and predicates. *(paper claim)*
  > 17-point gain over RelationField on spatial predicates. Very recent; check
  the paper and code exist before relying on it.

### 2.4 Relations for task reasoning and navigation

- **HOV-SG**: hierarchical floor → room → object graph with CLIP features, built for
  language navigation.
- **ReasoningGraph** ([arXiv 2602.02456](https://arxiv.org/abs/2602.02456)):
  hierarchical graph whose object–object edges are encoded by a VLM; an LLM
  plans and the VLM checks subtasks against relations. Runs on a quadruped.
- **VL-Nav** ([arXiv 2502.00931](https://arxiv.org/html/2502.00931)), **FSR-VLN**
  ([arXiv 2509.13733](https://arxiv.org/pdf/2509.13733)), **SpaceMCP**
  ([arXiv 2611.15680](https://arxiv.org/html/2611.15680)): an LLM or VLM reads or queries the
  graph (distances, positions) at plan time, rather than storing every relation.

Lesson: store **viewer-independent** relations (support, containment,
attachment, part-of, adjacency, functional) in the graph. Compute
**viewer-dependent** relations ("left of the sofa", "in front of the TV") at query time
from object poses and the robot's or user's viewpoint, as BBQ and SpaceMCP do.

## 3. Comparison against our constraints

Our constraints: RGB-only input (depth comes from a model), streaming and
incremental, open vocabulary (NOVIC), dynamic updates, a single desktop GPU,
and relations must reach the planner.

| Approach | RGB-only | Incremental | Open vocab | No training | Fits dynamic updates | Effort |
|---|---|---|---|---|---|---|
| Current geometry rules | yes | yes | yes (predicate-free) | yes | yes | — |
| Extra geometry rules (§4 step 1) | yes | yes | n/a | yes | yes | low |
| MonoSSG / SceneGraphFusion | yes / RGB-D | yes | no (27 predicates) | no | partly | high |
| VL-SAT | needs points | no | no | no | no | high |
| ConceptGraphs-style LLM edges | yes | no (batch) | yes | yes | needs re-query | medium |
| Open3DSG | needs mesh | no | yes | no (distillation) | no | high |
| RelationField | needs NeRF | no | yes | per scene | no | high |
| OpenFunGraph | yes | no | yes | yes | needs re-query | medium–high |
| OSU-3DSG (VLM top-5 predicates) | yes | per pair | yes | yes | per changed pair | medium |
| RelateAnything multi-view pooling | yes | yes (per frame) | yes | yes | per changed pair | low–medium (harness exists) |

## 4. Proposed method: geometry-gated, multi-view relation scoring

Three layers. Each layer can be evaluated and shipped on its own.

**Step 1 — extend the geometric layer (cheap, deterministic).**
- Keep wall planes (and the floor) as **anchor nodes**. Don't drop them before
  relation building.
- `attached to` / `hanging on`: there is no support beneath the object, its points touch a wall
  plane or a vertical face of another object within a few cm, and its base is above the floor.
- `above` / `below`: footprints overlap, with a vertical gap larger than the contact
  tolerance, e.g. a lamp over a table.
- `leaning against`: the object is supported by the floor or a parent, its main axis is tilted,
  and its top touches another object's vertical face.
- Allow **multiple edges per object**. Keep the support tree for navigation
  and planning, and add a separate typed edge list next to it, as `next_to` already does.

**Step 2 — candidate pairs from geometry.** Pairs closer than about 0.5 m in 3D,
or in a support or containment relation, **and** visible together in at least *k*
frames. This keeps the pair count near linear in the number of objects and
avoids asking a model about pairs that can't be related.

**Step 3 — open-vocabulary predicate scoring over several views.** For each candidate pair,
pick the *N* best views where both objects are seen (largest joint mask area,
least occlusion). Two scorers can be swapped:
- (a) **RelateAnything**: fast. Scores a fixed but editable predicate list on every
  view, then averages the calibrated scores across views. Already wired into
  `evaluation/relations/ra_predict.py`.
- (b) **VLM prompt** (OSU-3DSG / ConceptGraphs style): give it the crop with both
  masks outlined, plus NOVIC names. Ask for the top-k predicates and a "none" option. Slower;
  run it only on pairs where (a) is unsure, or offline.

**Fusion rule.** Geometry decides support, containment and adjacency whenever its
test is conclusive. The learned scorer adds semantic and functional predicates. It
overrides geometry only where geometry returns "support unknown", or where geometry and the
scorer agree on the parent and differ only in type. This is the harness's
"hybrid 1/2", extended to new predicates. Store a confidence and the number of views
supporting each edge.

**Step 4 — dynamic updates.** When `scripts/update_scene_graph.py` adds or removes
nodes, recompute steps 2–3 only for pairs that touch the changed nodes. Cache
pair scores by `(id_a, id_b)`.

**Step 5 — planner.** Change `serializer.py` and `scene_memory.py` to send
typed edges (`{subject, predicate, object, confidence}`) to Gemini. Compute
viewer-dependent relations at query time from node centroids and the robot pose.

## 5. Evaluation plan

1. **3RScan + 3DSSG with ground-truth objects**: the existing harness. Report support-parent
   accuracy, predicate R@1 / R@3 and mR@k per predicate group, so results can be compared
   with MonoSSG, Open3DSG and OSU-3DSG.
2. **Full pipeline on 3RScan / Replica**: the same metrics with predicted objects.
   This measures how much detection, fusion and naming errors cost.
3. **Downstream**: planner success on relation queries ("the mug on the desk next to
   the laptop") with and without typed edges.
4. **Runtime**: ms per pair and per frame; check streaming still keeps up.

## 6. Open questions

- What do the existing harness results say? They decide whether RelateAnything is
  good enough or a VLM is needed for step 3.
- Which VLM can run locally next to the pipeline on one GPU (Qwen-VL class), and
  should Gemini be used offline only?
- Which predicate list? Proposal: the 3DSSG predicates that are viewer-independent, plus
  a small functional set from OpenFunGraph.

## Sources

- DoVSG / pipeline docs: `docs/full_pipeline.md`, `docs/architecture_explainers/08_relations.html`
- [BBQ, arXiv 2406.07113](https://arxiv.org/abs/2406.07113)
- [SceneGraphFusion, arXiv 2103.14898](https://ar5iv.labs.arxiv.org/html/2103.14898)
- [MonoSSG, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Wu_Incremental_3D_Semantic_Scene_Graph_Prediction_From_RGB_Sequences_CVPR_2023_paper.pdf), [3DSSG code](https://www.github.com/ShunChengWu/3DSSG)
- [VL-SAT, arXiv 2303.14408](https://arxiv.org/abs/2303.14408)
- [Renz et al., arXiv 2509.11895](https://arxiv.org/html/2509.11895v1)
- [Object-centric 3DSSG, arXiv 2510.04714](https://arxiv.org/pdf/2510.04714)
- [ConceptGraphs, arXiv 2309.16650](https://ar5iv.labs.arxiv.org/html/2309.16650)
- [Open3DSG, arXiv 2402.12259](https://arxiv.org/pdf/2402.12259)
- [RelationField, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Koch_RelationField_Relate_Anything_in_Radiance_Fields_CVPR_2025_paper.html)
- [OpenFunGraph, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Open-Vocabulary_Functional_3D_Scene_Graphs_for_Real-World_Indoor_Spaces_CVPR_2025_paper.html)
- [OSU-3DSG, arXiv 2511.05894](https://arxiv.org/abs/2511.05894)
- [RelateAnything, arXiv 2609.12552](https://arxiv.org/pdf/2609.12552), [relsgg-vits16](https://huggingface.co/maelic/relsgg-vits16)
- [GHOST, arXiv 2610.16455](https://arxiv.org/abs/2610.16455), [GEODE, CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/41204)
- [ReasoningGraph, arXiv 2602.02456](https://arxiv.org/abs/2602.02456)
- [VL-Nav, arXiv 2502.00931](https://arxiv.org/html/2502.00931), [FSR-VLN, arXiv 2509.13733](https://arxiv.org/pdf/2509.13733), [SpaceMCP, arXiv 2611.15680](https://arxiv.org/html/2611.15680)
