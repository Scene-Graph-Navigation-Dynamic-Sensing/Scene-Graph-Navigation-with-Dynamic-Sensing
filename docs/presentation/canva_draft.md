# Draft: 4 slides for the Canva deck (inserted before "Thank you")

Few words, mostly visuals. All images are in this folder.

---

## Slide A: Object relations in the scene graph

**Title:** Hierarchy + Mesh: how objects relate

| Left (60%) | Right (40%) |
|---|---|
| `graph_overlay.jpg`: our memory graph on a real frame | `diagram_hierarchy_mesh.png`: tree + side edges |

**Three chips under the images:**
- 🟢 **Hierarchy**: on · inside · belong
- 🟠 **Mesh**: next to · attached to · above
- 🧱 **Walls** found as planes (RANSAC)

**Footer line:** 100% geometry, no training. Feeds the robot's LLM planner.

---

## Slide B: When the room changes

**Title:** Keeping relations right between visits

- Top: `diagram_update.png` (full width)
- Bottom left: `infinigen_group_remove.jpg` (visit 1 vs visit 2)
- Bottom right: `infinigen_outcomes.png`

**Two callouts:**
- **6 synthetic episodes** with exact ground truth
- **Lamp moved with its table, id kept** (DoVSG: left behind)

**Footer:** 77% of changed objects were never detected, so perception is the limit.

---

## Slide C: Are the relations right?

**Title:** Checked against human labels

- Left: `support_accuracy.png`
- Right: `diagram_local_top.png` (the fix)

**Three big numbers:**
| **84.4%** | **27 vs 1** | **p = 2×10⁻⁷** |
|---|---|---|
| right support (3RScan) | objects fixed vs broken | significant gain |

**Small line:** Replica (real perception): 64% of objects found; misses are flat wall items.

---

## Slide D: Do relations help the robot?

**Title:** Relations help find the right goal

- Center: `grounding.png`
- Big number: **53% → 71%** right goal object when the graph has the relation

**Icon row (4 ticks):**
- ✅ Relations are right
- ✅ Survive real perception
- ✅ Survive scene changes
- ✅ Help navigation

**Next:** Go2 demo · smaller-object detection
