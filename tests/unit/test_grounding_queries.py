"""Query making and the room JSON of the grounding experiment (evaluation/grounding/ground_3rscan.py)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ground_3rscan", Path(__file__).resolve().parents[2] / "evaluation" / "grounding" / "ground_3rscan.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

META = {"scan": "s0",
        "objects": {"1": "floor", "2": "bed", "3": "sofa", "4": "pillow", "5": "pillow", "6": "wall", "7": "lamp"},
        "gt": [["4", "2", "lying on"], ["5", "3", "lying on"], ["2", "1", "standing on"], ["7", "6", "attached to"]],
        "voxel_tree": [["2", "floor", "on"], ["3", "floor", "on"], ["4", "2", "on"], ["5", "floor", None],
                       ["7", "floor", None]],
        "voxel_next_to": [["2", "3", "next to"]], "voxel_extra": [["7", "attached to", "6"]]}


def test_a_query_names_the_relation_only_its_target_has():
    qs = G.scan_queries(META, 10)
    assert [(q["target"], q["query"]) for q in qs] == [("4", "the pillow on the bed"), ("5", "the pillow on the sofa")]
    assert [G.graph_has(META, q) for q in qs] == [True, False]     # pillow 5's support was missed


def test_room_json_with_and_without_relations():
    room, valid = G.scan_room(META, with_relations=True)
    assert {"1", "4", "floor"} <= valid
    pillow = next(c for c in room["2"]["contains"] if c["id"] == "4")
    assert pillow == {"id": "4", "class": "pillow", "relation": "on"}
    lamp = next(c for c in room["floor"]["contains"] if c["id"] == "7")
    assert lamp["relation"] == "support unknown" and lamp["also"] == ["attached to 6 (wall)"]
    names, _ = G.scan_room(META, with_relations=False)
    assert next(c for c in names["floor"]["contains"] if c["id"] == "7") == {"id": "7", "class": "lamp"}
