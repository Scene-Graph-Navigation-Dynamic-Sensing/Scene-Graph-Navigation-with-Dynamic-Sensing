"""planner.plan(hypotheses=True): an appeared region is searched before guessed furniture, but never before a place
the memory has for the target itself."""
import json
from types import SimpleNamespace

import pytest

import task_planning.planner as planner


class Client:
    def __init__(self, call, matches="none", names="none"):
        self.call, self.matches, self.names = call, matches, names

    def generate(self, system_prompt, user_prompt, tools=None, temperature=None):
        if system_prompt == planner.NAMES_PROMPT:
            return f"NAMES: {self.names}"
        return f'THOUGHT: t\nMATCHES: {self.matches}\nCALL: tool_navigate_to_receptacle("{self.call}")'


@pytest.fixture
def sg(tmp_path, monkeypatch):
    nodes = {k: SimpleNamespace(node_class=c) for k, c in
             (("floor_0", "floor"), ("bed_0", "bed"), ("chair_0", "chair"), ("chair_1", "chair"), ("handbag_0", "handbag"))}
    data = {"scene_graph": SimpleNamespace(object_nodes=nodes, root=SimpleNamespace(node_id="floor_0")),
            "node_centroids": {k: [1.0, 1.0, 0.5] for k in nodes if k != "floor_0"}, "node_embeddings": {}}
    monkeypatch.setattr(planner, "load_scene_graph", lambda p: data)
    monkeypatch.setattr(planner, "build_room_json", lambda g, with_relations=True: {"floor_0": {"class": "floor", "contains": []}})
    hyp = lambda i, p, x: {"id": f"appeared_{i}", "kind": "appeared", "centroid": [x, 0.0, 0.1], "size_m": 0.2, "P": p,
                           "support": "floor_0", "extent": [0.2, 0.2, 0.2]}
    (tmp_path / "s_hypotheses.json").write_text(json.dumps({"hypotheses": [hyp(0, 0.7, 5.0), hyp(1, 0.9, 6.0)]}))
    return tmp_path / "s.pkl"


def test_unknown_target_goes_to_the_likeliest_appeared_region(sg):
    p = planner.plan(sg, "find the jar", Client("bed_0"), hypotheses=True)
    assert (p.receptacle_id, p.receptacle_class, p.navigation_target) == ("appeared_1", "unknown object", [6.0, 0.0, 0.1])
    assert p.target_ids == []


def test_then_the_next_region_then_the_furniture(sg):
    c = Client("bed_0")
    assert planner.plan(sg, "find the jar", c, hypotheses=True, searched=("appeared_1",)).receptacle_id == "appeared_0"
    assert planner.plan(sg, "find the jar", c, hypotheses=True, searched=("appeared_1", "appeared_0")).receptacle_id == "bed_0"


def test_a_known_target_keeps_its_own_place(sg):
    assert planner.plan(sg, "find the chair", Client("chair_0", "chair_0, chair_1"), hypotheses=True).receptacle_id == "chair_0"
    assert planner.plan(sg, "find the chair", Client("chair_1", "chair_1"), hypotheses=True,
                        searched=("chair_0",)).receptacle_id == "chair_1"


def test_a_target_known_under_another_name_keeps_its_place(sg):
    p = planner.plan(sg, "find the basket", Client("bed_0", names="handbag"), hypotheses=True)
    assert (p.receptacle_id, p.target_ids) == ("handbag_0", ["handbag_0"])


def test_the_model_may_answer_a_region_itself(sg):
    p = planner.plan(sg, "find the jar", Client("appeared_0", "appeared_0"), hypotheses=True)
    assert (p.receptacle_id, p.target_ids) == ("appeared_0", [])


def test_belief_baseline_ranks_places_and_keeps_known_targets(sg):
    class Belief(Client):
        def generate(self, system_prompt, user_prompt, tools=None, temperature=None):
            if "how likely the object is" in system_prompt:
                assert "appeared" not in user_prompt and "floor_0" not in user_prompt
                return "bed_0: 1\nchair_0: 9\nchair_1: 2\nhandbag_0: 0"
            return super().generate(system_prompt, user_prompt, tools, temperature)

    assert planner.plan(sg, "find the jar", Belief("bed_0"), belief=True, robot_xy=(0.0, 0.0)).receptacle_id == "chair_0"
    assert planner.plan(sg, "find the jar", Belief("bed_0"), belief=True, searched=("chair_0",)).receptacle_id == "chair_1"
    assert planner.plan(sg, "find the handbag", Belief("handbag_0", "handbag_0"), belief=True).receptacle_id == "handbag_0"


def test_off_and_without_hypotheses(sg):
    assert planner.plan(sg, "find the jar", Client("bed_0"), hypotheses=True, hypotheses_first=False).receptacle_id == "bed_0"
    assert planner.plan(sg, "find the jar", Client("bed_0")).receptacle_id == "bed_0"
