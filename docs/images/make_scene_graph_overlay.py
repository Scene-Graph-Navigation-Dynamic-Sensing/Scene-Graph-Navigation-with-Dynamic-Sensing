"""Draw a saved scene graph on one of its own frames: object centroids projected with the frame's aligned
pose, edges coloured by relation. Adapted from docs/presentation/scripts/graph_overlay.py.
Run from the repo root on the server. docs/images/scene_graph_room_0.jpg:
    SKIP_REL=above python docs/images/make_scene_graph_overlay.py explore_room_0_v2 data/raw/explore_room_0 OUT.jpg 96"""
import sys
import numpy as np, cv2, yaml
sys.path.insert(0, ".")
cfg = yaml.safe_load(open("configs/pipeline.yaml"))
from object_fusion._dovsg_import import ensure_dovsg_importable
ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])
from scene_graph.storage.serializer import load_scene_graph
from navigation.voxel_map import PersistedVoxelMap

name, E, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PROC = f"data/processed/{name}"
d = load_scene_graph(f"outputs/scene_graphs/{name}.pkl")
vm = PersistedVoxelMap.from_dict(d["voxel_map"])
g = d["scene_graph"]
cam = {k.strip(): float(v) for k, v in (l.split(":", 1) for l in open(E + "/camera.yaml")
       if ":" in l and l.split(":")[0].strip() in ("fx", "fy", "cx", "cy", "depth_scale"))}
cent = {}
for o in d["instance_objects"]:
    if not len(o["indexes"]):
        continue
    p = vm.index_to_point(np.asarray(o["indexes"])) + vm.resolution / 2
    cent[o["class_id"]] = (np.median(p, 0), o["class_name"])
n_frames = len(__import__("os").listdir(f"{PROC}/poses"))

def project(f):
    c2w = np.loadtxt(f"{PROC}/poses/{f:06d}.txt").reshape(4, 4)
    dep = cv2.imread(f"{E}/depth/{f:06d}.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / cam.get("depth_scale", 1000.0)
    w2c = np.linalg.inv(c2w)
    out = {}
    for cid, (c, n) in cent.items():
        q = w2c[:3, :3] @ c + w2c[:3, 3]
        if q[2] < 0.3:
            continue
        u, v = cam["fx"] * q[0] / q[2] + cam["cx"], cam["fy"] * q[1] / q[2] + cam["cy"]
        if 20 <= u < dep.shape[1] - 20 and 20 <= v < dep.shape[0] - 20 and (dep[int(v), int(u)] == 0 or q[2] < dep[int(v), int(u)] + 0.6):
            out[cid] = (int(u), int(v), n)
    return out

f = int(sys.argv[4]) if len(sys.argv) > 4 else max(range(0, n_frames, 4), key=lambda f: len(project(f)))
P = project(f)
img = cv2.imread(f"{E}/rgb/{f:06d}.jpg")
ov = img.copy()
col = {"on": (60, 200, 60), "next to": (255, 170, 40), "attached to": (60, 60, 230), "above": (200, 60, 200), "inside": (60, 200, 200)}
edges = []
for cid, nd in g.object_nodes.items():
    if nd.parent is not None and nd.parent.node_id in P and cid in P and nd.parent_relation in ("on", "inside"):
        edges.append((cid, nd.parent.node_id, nd.parent_relation))
for e in getattr(g, "next_to", []) or []:
    if e["a"] in P and e["b"] in P:
        edges.append((e["a"], e["b"], "next to"))
for e in getattr(g, "relations", []) or []:
    if e["subject"] in P and e["object"] in P:
        edges.append((e["subject"], e["object"], e["predicate"]))
edges = [e for e in edges if e[2] not in __import__("os").environ.get("SKIP_REL", "").split(",")]
for a, b, r in edges:
    cv2.line(ov, P[a][:2], P[b][:2], col.get(r, (255, 255, 255)), 4, cv2.LINE_AA)
img = cv2.addWeighted(ov, 0.85, img, 0.15, 0)
for cid, (u, v, n) in P.items():
    cv2.circle(img, (u, v), 9, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (u, v), 9, (40, 40, 40), 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (u + 12, v - th - 6), (u + 18 + tw, v + 4), (30, 30, 30), -1)
    cv2.putText(img, n, (u + 15, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
y = img.shape[0] - 20
for r, c in col.items():
    if any(e[2] == r for e in edges):
        cv2.line(img, (20, y), (60, y), c, 5, cv2.LINE_AA)
        cv2.putText(img, r, (68, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        y -= 30
cv2.imwrite(OUT, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("frame", f, "objects", len(P), "edges", len(edges), sorted({e[2] for e in edges}), "total objects", len(cent))
