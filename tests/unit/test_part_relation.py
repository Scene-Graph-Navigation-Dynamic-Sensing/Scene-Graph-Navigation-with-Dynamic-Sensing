"""A part (handle, lid, ...) belongs to the object it touches most, not to a near one."""
from pathlib import Path

import numpy as np
import yaml

from scene_graph.builder.dovsg_relations import build_scene_graph_dovsg

REPO_ROOT = Path(__file__).resolve().parents[2]
SGG_ROOT = yaml.safe_load((REPO_ROOT / "configs/pipeline.yaml").read_text())["external"][
    "scene_graph_generation_root"]


class _FakeViewDataset:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float32)

    def index_to_point(self, indexes):
        return self.points[np.asarray(indexes)]


def _graph(parts):
    points, objects, start = [], [], 0
    for name, pts in parts:
        points.append(pts)
        objects.append({"class_id": f"{name}_0", "class_name": name, "indexes": np.arange(start, start + len(pts))})
        start += len(pts)
    return build_scene_graph_dovsg(_FakeViewDataset(np.vstack(points)), objects, SGG_ROOT, resolution=0.01)


def test_handle_belongs_to_the_cabinet_it_is_on():
    rng = np.random.default_rng(0)
    cabinet = rng.uniform([0, 0, 0], [0.6, 0.5, 0.9], (5000, 3))
    table = rng.uniform([0.9, 0, 0], [1.9, 0.8, 0.75], (5000, 3))          # 0.3 m away: too far to count
    far = rng.uniform([5, 5, 0], [6, 6, 1], (3000, 3))                      # skipped by its box
    handle = rng.uniform([0.58, 0.2, 0.5], [0.62, 0.3, 0.55], (100, 3))    # on the cabinet's side
    g = _graph([("cabinet", cabinet), ("table", table), ("sofa", far), ("handle", handle)])
    node = g.object_nodes["handle_0"]
    assert node.parent.node_id == "cabinet_0" and node.parent_relation == "belong" and node.is_part
