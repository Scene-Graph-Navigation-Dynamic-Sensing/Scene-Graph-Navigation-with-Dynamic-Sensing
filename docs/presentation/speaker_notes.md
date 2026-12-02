# Speaker notes: 7. Object Relations (slides 14-17)

About 1 to 1.5 minutes per slide. Point at the visual as you speak.

---

## Slide 14: Hierarchy + Mesh

**Say:**

"My part is the relations between objects in the scene graph. A list of objects
tells the robot *what* is in the room; relations tell it *where things are with
respect to each other*, so a command like 'go to the lamp on the table' can be
understood.

On the right is how the graph is organised. It has two layers.
The **hierarchy** is a support tree: every object has exactly one parent, the
thing it rests on. The floor holds the sofa and the table; the table holds the cup
and the lamp. A book can be *inside* a cabinet, and a handle *belongs* to it.

On top of the tree is a **mesh** of side edges that don't change the tree:
*next to*, *above*, and *attached to*. To get *attached to*, walls are detected
as planes with RANSAC, so a picture or a window can be linked to its wall.

On the left is our real graph from a test room: each dot is an object our
pipeline detected, with its relations.

Everything is computed from the 3D geometry: footprints, heights and gaps
between objects. No training is needed, it runs fast, and the result is given to
the LLM planner as a small JSON file."

**If asked how "on" is decided:** footprints must overlap, and the support's top
must be within 10 cm below the object's base (or 15 cm into it).

---

## Slide 15: Updates Between Visits

**Say:**

"Our robot is a Go2 that only navigates, so the room changes *between* visits:
someone moves or removes things while the robot is away. The relations must stay
correct after that.

The flow at the top: we compare the memory graph with the new visit. For each
object we ask: is it still there? If it is absent, is it moved or removed?
Then the relations follow the support. If a table is **removed**, the unseen
items that were on it are removed too. If the table is **moved**, the items on it
move with it and keep their ids. If we cannot find an item, it is marked
*stale*: we keep it, but we know to check it again.

To test this with exact ground truth we used synthetic Infinigen rooms. The
photos show one change: in visit 2, the side table was taken away together with
its lamp.

The chart compares our update with the DoVSG baseline on 26 changed objects in 6
episodes. Where the object was in memory, ours did better: for example, a lamp
pushed along with its table was moved correctly and kept its id, while DoVSG left
it in the old place. But the tallest bars matter most: 20 of the 26 changed
objects were never detected in the first place. So the limit today is
perception, not the update rules."

**If asked about the group rules:** they are covered by unit tests; in these
rooms the side tables themselves were rarely detected.

---

## Slide 16: Are They Right?

**Say:**

"Are the relations correct? We checked against **human labels**: the 3RScan
dataset with 3DSSG annotations, 60 real scans, 539 objects.

The chart shows how often we find the right support. Our geometry first got
79.6%. The learned model RelateAnything gets 81.4%.

We found why we were missing some: on a sofa, the backrest makes the sofa's
'top' look half a metre above the cushion, so the cushion seemed to float, as on
the left drawing. The fix, on the right, is to measure the support's top *only
under the object*. With that, geometry reaches **84.4%**, better than the learned
model, with no training.

The numbers at the bottom: the fix corrected 27 objects and broke only 1. That is
statistically significant, p equals 2 times 10 to the minus 7. On the synthetic
rooms it broke nothing.

With our real perception pipeline on Replica, 64% of the objects are found; the
missed ones are mostly flat things on walls, such as plugs, switches and blinds."

**If asked about the hybrid (88.9%):** combining geometry with RelateAnything is
higher, but it needs a second GPU model and ground-truth masks were used to get
that number; we keep it as future work.

---

## Slide 17: Helping Navigation

**Say:**

"Finally: do relations actually help the robot? We tested goal grounding. We
generated 98 commands like 'go to the pillow on the bed' from the 3DSSG
annotations, and asked a local LLM, Qwen 2.5 7B, to pick the target object from
the room description, once with object names only and once with relations.

When the graph contains the relation the command uses, the right object is picked
**71% of the time instead of 53%**. When the relation is missing from the graph,
both are poor, which tells us better relation recall gives better navigation
directly.

So, to summarise: the relations are correct against human labels, they hold up
with real perception, they are kept correct when the scene changes, and they help
the robot pick the right goal.

Next, we will show this on the Go2 robot in simulation, and improve detection of
small objects, which is the main limit we found."

---

## Likely questions

| Question | Short answer |
|---|---|
| Why not a learned relation model? | Tested: geometry with the fix (84.4%) beats RelateAnything alone (81.4%), needs no training or extra GPU, and updates cleanly. |
| Why do 77% of changes go undetected? | Small objects (books, decorations) and side tables are missed by detection; the update can only act on objects in memory. |
| How do you know the fix isn't overfitted? | Only two settings were compared; 27 fixed vs 1 broken; no scan got worse; on Infinigen 0 broken. A held-out scan check is planned. |
| What does the planner see? | A JSON per room: each object, its parent and relation, side edges, and status (stale / last seen on). |
| What if the relation isn't in the graph? | Grounding falls to names only, so detection and relation recall set the ceiling. |
