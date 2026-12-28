import json
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS

from task_planning.planner import previous_neighbour


def test_prior_neighbour_requires_unique_evidence():
    root = NS(node_id="floor")
    item = NS(node_class="cup", parent=root)
    nodes = {"a": item, "b": item, "x": NS(node_class="book", parent=root)}
    event = {"from": [0.1, 0, 0], "previous": {"support": "desk"}}
    g = NS(root=root, object_nodes=nodes, place_history_enabled=True, place_history={"a": [event]},
           relations=[dict(subject="x", predicate="on", object="desk")])
    centres = {"a": [2, 0, 0], "b": [4, 0, 0], "x": [0, 0, 0]}

    def choose():
        return previous_neighbour("get the cup next to the books", g, centres, nodes, "b")

    assert choose() == "a"
    g.next_to = [dict(a="x", b="b")]
    assert choose() is None
    g.next_to = []
    g.place_history["b"] = [event]
    assert choose() is None
    del g.place_history["b"]
    event["previous"]["support"] = "floor"
    assert choose() is None
    event["previous"]["also"] = ["next to x"]
    assert choose() == "a"
    g.place_history_enabled = False
    assert choose() is None


def test_search_preserves_whole_ids(tmp_path):
    path = tmp_path / "verify.json"
    path.write_text(json.dumps({"seen_nodes": ["filing cabinet_0", "coffee table_0", "lamp_1"]}))
    script = (Path(__file__).resolve().parents[2] / "scripts/sim_go_to.sh").read_text()
    block = script[script.index("SEEN_LINES="):]
    block = block[:block.index("[[ -z $DYNAMIC ]]")]
    setup = """
set -eu
TARGET=test SHARED=/tmp LOOK=test NODE='filing cabinet_0' SEEN_JSON=$1
SEARCHED=(filing cabinet_0)
UNSEEN=(point)
beside_unseen() { echo 'coffee table_0'; }
"""
    check = """
[[ ${#SEARCHED[@]} == 4 && ${SEARCHED[2]} == 'filing cabinet_0' && ${SEARCHED[3]} == lamp_1 ]]
"""
    subprocess.run(["bash", "-c", setup + block + check, "test", str(path)], check=True)
