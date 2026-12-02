"""Draw the memory scene graph of an Infinigen episode on one of its frames
(graph_overlay.jpg): object centroids projected with the frame's pose, edges
coloured by relation. Run from a repo clone whose outputs/ holds the benchmark's
graphs: python docs/presentation/scripts/graph_overlay.py [frame]"""
import json, sys
import numpy as np, cv2, yaml
sys.path.insert(0, ".")
cfg = yaml.safe_load(open("configs/pipeline.yaml"))
from object_fusion._dovsg_import import ensure_dovsg_importable
ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
from scene_graph.storage.serializer import load_scene_graph
from navigation.voxel_map import PersistedVoxelMap

E = "/mnt/ravindu/rvk_HDD/Ravindu/dynamic_scenes/living_room_s0_ep001"
name = "lrs0_ep001_memory"
O = "/mnt/ravindu/rvk_HDD/Ravindu/presentation_assets/"
d = load_scene_graph(f"outputs/scene_graphs/{name}.pkl")
vm = PersistedVoxelMap.from_dict(d["voxel_map"])
g = d["scene_graph"]
shift = -float(np.asarray(json.load(open(f"data/processed/{name}/gravity_alignment.json"))["transform"])[2, 3])
cam = {k.strip(): float(v) for k, v in (l.split(":", 1) for l in open(E + "/camera.yaml") if ":" in l and l.split(":")[0].strip() in ("fx", "fy", "cx", "cy"))}
cent = {}
for o in d["instance_objects"]:
    p = vm.index_to_point(np.asarray(o["indexes"])) + vm.resolution / 2
    p[:, 2] += shift
    cent[o["class_id"]] = (np.median(p, 0), o["class_name"])

def project(f):
    c2w = np.loadtxt(f"{E}/poses/{f:06d}.txt").reshape(4, 4)
    dep = np.load(f"{E}/depth/{f:06d}.npy")
    w2c = np.linalg.inv(c2w)
    out = {}
    for cid, (c, n) in cent.items():
        q = w2c[:3, :3] @ c + w2c[:3, 3]
        if q[2] < 0.3:
            continue
        u, v = cam["fx"] * q[0] / q[2] + cam["cx"], cam["fy"] * q[1] / q[2] + cam["cy"]
        if 20 <= u < dep.shape[1] - 20 and 20 <= v < dep.shape[0] - 20 and q[2] < dep[int(v), int(u)] + 0.6:
            out[cid] = (int(u), int(v), n)
    return out

best = max(range(0, 450, 6), key=lambda f: len(project(f)))
f = int(sys.argv[1]) if len(sys.argv) > 1 else best
P = project(f)
img = cv2.imread(f"{E}/rgb/{f:06d}.png")
ov = img.copy()
col = {"on": (60, 200, 60), "next to": (255, 170, 40), "attached to": (60, 60, 230), "above": (200, 60, 200), "inside": (60, 200, 200)}
edges = []
for cid, nd in g.object_nodes.items():
    if nd.parent is not None and nd.parent.node_id in P and cid in P and nd.parent_relation in ("on", "inside"):
        edges.append((cid, nd.parent.node_id, nd.parent_relation))
for e in getattr(g, "next_to", []):
    if e["a"] in P and e["b"] in P:
        edges.append((e["a"], e["b"], "next to"))
for e in getattr(g, "relations", []):
    if e["subject"] in P and e["object"] in P:
        edges.append((e["subject"], e["object"], e["predicate"]))
for a, b, r in edges:
    cv2.line(ov, P[a][:2], P[b][:2], col.get(r, (255, 255, 255)), 4, cv2.LINE_AA)
img = cv2.addWeighted(ov, 0.85, img, 0.15, 0)
for cid, (u, v, n) in P.items():
    cv2.circle(img, (u, v), 9, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (u, v), 9, (40, 40, 40), 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (u + 12, v - th - 6), (u + 18 + tw, v + 4), (30, 30, 30), -1)
    cv2.putText(img, n, (u + 15, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
y = img.shape[0] - 20
for r, c in col.items():
    if any(e[2] == r for e in edges):
        cv2.line(img, (20, y), (60, y), c, 5, cv2.LINE_AA)
        cv2.putText(img, r, (68, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        y -= 30
cv2.imwrite(O + "graph_overlay.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("frame", f, "objects", len(P), "edges", len(edges), sorted({e[2] for e in edges}))
