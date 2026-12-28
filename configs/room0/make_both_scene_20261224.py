"""Make the memory explore_room_0_v2_both from explore_room_0_v2_ra3d: same map, objects and support tree, with
side relations = the geometric ones + RelateAnything3D's (relations_3d.scene_edges.apply mode "both").

    python make_both_scene.py REPO SRC_SCENE DST_SCENE
"""
import pickle
import sys
import uuid
from pathlib import Path

repo, src, dst = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(repo))
from object_fusion._dovsg_import import ensure_dovsg_importable  # noqa: E402

ensure_dovsg_importable("/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation")
from relations_3d import scene_edges  # noqa: E402
from scene_graph.storage.serializer import _write_json_tree, _write_pickle  # noqa: E402

sg = repo / "outputs" / "scene_graphs"
p = pickle.load(open(sg / f"{src}.pkl", "rb"))
g = p["scene_graph"]
assert getattr(g, "relations3d_mode", None) == "ra3d", g.relations3d_mode
ra = [e for e in g.relations if e.get("source") == scene_edges.SOURCE]
g.relations = list(getattr(g, "relations_geometric", []) or [])
del g.relations_geometric
scene_edges.apply(g, ra, "both")
p["save_id"] = uuid.uuid4().hex
_write_pickle(sg / f"{dst}.pkl", p)
_write_json_tree(sg, dst, g, p["node_embeddings"], p["node_centroids"], p["instance_objects"])
n_geo = sum(e.get("source") != scene_edges.SOURCE for e in g.relations)
print(f"{dst}: {len(g.relations)} side relations ({n_geo} geometric + {len(g.relations) - n_geo} RelateAnything3D), "
      f"next_to {len(getattr(g, 'next_to', []) or [])}, side_source {g.side_source}")
