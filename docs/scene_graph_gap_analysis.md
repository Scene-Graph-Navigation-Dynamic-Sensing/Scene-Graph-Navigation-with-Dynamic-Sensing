# Gaps in our 3D scene graph, and a better approach

Date: 2026-11-30. Broadens `docs/relations_literature_review.md` from relations
to the whole scene graph: what our pipeline lacks compared with 2024–2026
work, and what to build instead.

Claims marked *(paper claim)* come from abstracts, project pages or search
snippets, not from result tables. Check the papers before quoting numbers.

## 1. What we have

RGB video → Depth Anything V3 + DROID-SLAM → Mask2Former panoptic masks →
NOVIC name + embedding per object → DoVSG multi-view fusion → geometric
relations → pickle / JSON → Gemini planner and A* navigation. Scene updates
use the DoVSG method, the co-visibility gate, and a dormant long-term memory.

Strengths worth keeping:
- Open-vocabulary names without a class list (NOVIC).
- Strong static results on Replica (ahead of ConceptGraphs, HOV-SG and
  ReasoningGraph on Acc@k and F-mIoU in our own runs).
- Change detection that is more developed than most scene-graph papers. DovSG
  only re-scans locally; we also model how often each object moves.

## 2. Gaps

| # | Gap | In our pipeline | What newer work does |
|---|---|---|---|
| G1 | **Only one level of hierarchy** | Floor root → objects. No floors, rooms, places or doors. Navigation uses an occupancy grid that is not linked to the graph. | Hydra, HOV-SG, KeySG, OVIGo-3DHSG, ReasoningGraph, LEXI-SG: building → floor → room → place → object, plus a navigation graph. |
| G2 | **Thin nodes** | A node has a name, an embedding and voxels. No caption, colour, material or state (open/closed), and no stored keyframes. | ConceptGraphs: VLM caption per node. KeySG: keyframes per node, described on demand. |
| G3 | **Few relation types** | on / inside / belongs / next to, plus the new attached to / above / leaning against. No semantic or functional edges. | Open3DSG, OSU-3DSG, RelationField: open-vocabulary predicates. OpenFunGraph, FunGraph, Functional-SLAM: functional edges such as "switch turns on lamp" and "knob opens drawer". |
| G4 | **Small objects and parts missed** | Mask2Former node recall is about 47–51%. Wall plugs, switches and vents are missing, but functional edges need exactly these. Adding YOLOE raised recall but hurt precision. | Open3DIS, OpenTrack3D: 2D-mask-guided proposals for small objects. Clio, FOUND-IT: detail is added only where the task needs it. |
| G5 | **Fixed granularity** | One detection threshold for every task. | Clio (information bottleneck) and FOUND-IT (*paper claim*: 79% higher accuracy on SG3D, real time on a Jetson Thor): granularity chosen per task, and tasks can arrive while the robot runs. |
| G6 | **Planner reads the whole graph** | `scene_memory.py` sends every receptacle and its contents to Gemini, with no relation types, attributes or rooms. This won't scale to a house. | KeySG: hierarchical retrieval-augmented generation (room → object → keyframe). BBQ: the LLM first picks target and anchor objects, then only their edges are built. |
| G7 | **Separate depth and pose models** | Depth Anything V3 plus DROID-SLAM, with scale handled separately. | LEXI-SG (MapAnything, per-room batches and a room pose graph), FOUND-IT (VGGT), VGGT-SLAM, MASt3R-SLAM: feed-forward reconstruction from monocular RGB. |
| G8 | **Evaluation mostly at object level** | Replica Acc@k, F-mIoU and node precision/recall; 3DSSG for relations. No room-level, graph-level or task-level scores. | OpenLex3D: tiered open-vocabulary labels for Replica, ScanNet++ and HM3D. The 2026 survey (Rotondi et al.): field-wide lack of task-level evaluation and of evidence that scene graphs beat simpler maps. |

G1, G2 and G6 matter most for our goal, **navigation**: "go to the mug on the
kitchen table" needs rooms, attributes and a planner that can search. G7
matters least: our ZED 2i trajectory error (2.6 cm) and relocalisation are
already good.

## 3. Proposed approach: a hierarchical, attribute-rich, queryable scene graph

Keep the perception front end and change detection. Rebuild the graph around
five layers and one query interface.

```
building
 └─ floor
     └─ room            (from the occupancy grid; doors as edges between rooms)
         └─ place       (free-space nodes for navigation, linked to A*)
             └─ object  (name, embedding, caption, attributes, keyframes, confidence)
                 └─ part / functional element (handle, knob, switch, plug)
edges: support tree · geometric extras · semantic (VLM) · functional · room adjacency
```

### Step A — rooms and places (closes G1; highest value)
- Segment rooms from the 2D occupancy grid that `navigation/` already builds:
  distance-transform and watershed, or Hydra-style free-space clustering.
  Occupancy-grounded room segmentation (arXiv 2606.13727) and ProClosure
  (arXiv 2609.12614) are the direct references.
- Doors are narrow passages between rooms. Rooms are named by a VLM or LLM
  from the objects they contain (HOV-SG does this from CLIP features).
- Place nodes are a sparse free-space graph, so A* can plan room → room →
  object, not only cell by cell.
- Each object links to the room containing its footprint.

### Step B — richer object nodes (closes G2)
- Store the ids of the best 3–5 keyframes per object. Fusion already knows
  which frames saw it.
- Use a VLM on those crops to produce a short caption and attributes (colour,
  material, state). Do it lazily, only when a query needs it, as KeySG does, so mapping
  doesn't slow down.

### Step C — relations (closes G3; in progress)
- Support tree plus geometric extras (`extra_relations.py`, done).
- Multi-view RelateAnything or VLM scoring for semantic predicates, on pairs
  chosen by geometry (see `relations_literature_review.md`).
- Functional edges between parts or elements and their objects, following
  OpenFunGraph. This needs Step D's small elements.

### Step D — detail on demand (closes G4 and G5)
- Keep Mask2Former as the precise base layer.
- When a task mentions small things ("turn on the light", "plug in the charger"),
  run a text-prompted detector (YOLOE with text prompts) only on the relevant
  room or surface keyframes, and add those nodes. This is the Clio / FOUND-IT idea
  without their clustering, and it avoids the precision loss of always running
  YOLOE.

### Step E — hierarchical retrieval for the planner (closes G6)
- Replace the whole-graph prompt with a staged search:
  1. The LLM picks rooms from room names and summaries.
  2. It picks candidate objects in those rooms by embedding, name and attributes.
  3. It gets their relations and keyframe captions to settle the choice.
- Compute viewer-dependent relations ("left of the sofa") at this stage from
  3D positions.

### Optional — feed-forward reconstruction (G7)
Try MapAnything or VGGT-SLAM per room, as in LEXI-SG, only if DROID-SLAM
drifts on long, multi-room walks. Low priority.

## 4. Evaluation

| Level | Data | Metric |
|---|---|---|
| Objects | Replica (existing), OpenLex3D labels | Acc@k, F-mIoU, tiered open-vocabulary scores |
| Relations | 3RScan + 3DSSG (existing harness) | support accuracy, predicate recall, precision |
| Rooms | multi-room scenes: HM3D, our 9 Infinigen rooms, Isaac warehouse | room segmentation precision/recall, object-to-room accuracy |
| Tasks | Isaac Sim with the Go2 (object mover logs ground truth) | success rate of "go to …" commands with and without hierarchy, attributes and relations; planner tokens and latency |

Replica scenes are mostly single rooms, so Step A cannot be judged on
Replica. The Infinigen houses and the warehouse built this month are the
natural test bed.

## 5. Suggested order

1. **Step C** finish and evaluate: already started, low risk.
2. **Step A** rooms, places and doors: largest gap, and it links to navigation.
3. **Step E** hierarchical retrieval: makes A and B usable by the planner.
4. **Step B** keyframes and lazy captions.
5. **Step D** detail on demand, then functional edges.

## Sources

- Survey: [3D Scene Graphs: Open Challenges and Future Directions, arXiv 2606.19383](https://arxiv.org/abs/2606.19383)
- Hierarchy: [OVIGo-3DHSG, arXiv 2507.12123](https://arxiv.org/pdf/2507.12123), [KeySG, arXiv 2510.01049](https://arxiv.org/pdf/2510.01049), [INHerit-SG, arXiv 2602.12971](https://arxiv.org/pdf/2602.12971), [ReasoningGraph, arXiv 2602.02456](https://arxiv.org/abs/2602.02456), [Occupancy-grounded room segmentation, arXiv 2606.13727](https://arxiv.org/pdf/2606.13727), [ProClosure, arXiv 2609.12614](https://arxiv.org/pdf/2609.12614), [Factorized 3DSG concepts, arXiv 2409.11972](https://arxiv.org/pdf/2409.11972)
- Task-driven: [Clio, arXiv 2404.13696](https://arxiv.org/abs/2404.13696) ([code](https://github.com/MIT-SPARK/Clio)), [FOUND-IT, arXiv 2605.25371](https://arxiv.org/pdf/2605.25371), [Just-In-Time Scene Graph Growth, arXiv 2607.13245](https://arxiv.org/pdf/2607.13245)
- Monocular / feed-forward: [LEXI-SG, arXiv 2605.13741](https://arxiv.org/pdf/2605.13741) ([project](https://ori-drs.github.io/lexisg-web/)), [VOIM, arXiv 2609.00775](https://arxiv.org/pdf/2609.00775), [OVI-MAP, arXiv 2603.26541](https://arxiv.org/pdf/2603.26541), [OGScene3D, arXiv 2603.16301](https://arxiv.org/html/2603.16301v1)
- Zero-shot / VLM graphs: [ZING-3D, arXiv 2510.21069](https://arxiv.org/pdf/2510.21069), [OpenSplatGraph, arXiv 2610.07569](https://arxiv.org/pdf/2610.07569), [Octree-Graph, arXiv 2411.16253](https://arxiv.org/pdf/2411.16253)
- Functional: [OpenFunGraph, arXiv 2503.19199](https://arxiv.org/pdf/2503.19199), [FunGraph, arXiv 2503.07909](https://arxiv.org/html/2503.07909), [Functional-SLAM, arXiv 2609.07497](https://arxiv.org/pdf/2609.07497), [ArtiSG, arXiv 2512.24845](https://arxiv.org/pdf/2512.24845)
- Small objects: [Open3DIS, arXiv 2312.10671](https://arxiv.org/pdf/2312.10671), [OpenTrack3D, arXiv 2512.03532](https://arxiv.org/html/2512.03532v1), [OpenIns3D, arXiv 2309.00616](https://arxiv.org/pdf/2309.00616)
- Dynamic: [DovSG, arXiv 2410.11989](https://arxiv.org/abs/2410.11989), [world-model review, arXiv 2610.08800](https://arxiv.org/pdf/2610.08800)
- Benchmarks: [OpenLex3D, arXiv 2503.19764](https://arxiv.org/abs/2503.19764), [OSMa-Bench, arXiv 2503.10331](https://arxiv.org/pdf/2503.10331)
- Relations: see `docs/relations_literature_review.md`
