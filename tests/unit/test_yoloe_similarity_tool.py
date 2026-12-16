import numpy as np

from task_planning.yoloe_similarity_tool import make_yoloe_similarity_tool


class FakeTextEmbedder:
    def __init__(self):
        self.embed_text_calls = 0

    def embed_text(self, texts):
        self.embed_text_calls += 1
        # deterministic: "red" queries point along +x, everything else along +y
        vec = np.array([1.0, 0.0, 0.0]) if "red" in texts[0].lower() else np.array([0.0, 1.0, 0.0])
        return np.stack([vec])


def _fixture():
    node_embeddings = {
        "mug_2": np.array([1.0, 0.0, 0.0]),   # matches "red" queries well
        "mug_5": np.array([0.0, 1.0, 0.0]),   # matches "red" queries poorly
    }
    embedder = FakeTextEmbedder()
    tool = make_yoloe_similarity_tool(node_embeddings, lambda: embedder)
    return tool, embedder


def test_cosine_similarity_ranks_the_better_match_first():
    tool, _ = _fixture()
    result = tool(["mug_2", "mug_5"], "the red mug")
    scores = result["scores"]
    assert list(scores.keys())[0] == "mug_2"
    assert scores["mug_2"] > scores["mug_5"]
    assert abs(scores["mug_2"] - 1.0) < 1e-6
    assert abs(scores["mug_5"] - 0.0) < 1e-6


def test_unknown_candidate_id_gets_null_score_not_a_crash():
    tool, _ = _fixture()
    result = tool(["mug_2", "nonexistent_99"], "the red mug")
    assert result["scores"]["nonexistent_99"] is None
    assert result["scores"]["mug_2"] is not None


def test_embedder_factory_called_at_most_once():
    node_embeddings = {"mug_2": np.array([1.0, 0.0, 0.0])}
    embedder = FakeTextEmbedder()
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        return embedder

    tool = make_yoloe_similarity_tool(node_embeddings, factory)
    tool(["mug_2"], "red")
    tool(["mug_2"], "blue")
    assert calls["n"] == 1  # lazy-loaded once, reused after
    assert embedder.embed_text_calls == 2  # but embed_text runs each call


# ── planner wiring: the tool is offered only for a graph with YOLOE node embeddings ──
from types import SimpleNamespace

import pytest

import task_planning.planner as planner


class RecordingClient:
    def __init__(self):
        self.tools = "unset"

    def generate(self, system_prompt, user_prompt, tools=None, temperature=None):
        self.tools = tools
        return 'THOUGHT: the mug.\nCALL: tool_navigate_to_receptacle("mug_2")'


def _plan_with_space(monkeypatch, space):
    graph = SimpleNamespace(object_nodes={"mug_2": SimpleNamespace(node_class="mug")})
    data = {"scene_graph": graph, "node_centroids": {"mug_2": [1.0, 2.0, 0.5]},
            "node_embeddings": {"mug_2": np.ones(512, dtype=np.float32)}, "embedding_space": space}
    monkeypatch.setattr(planner, "load_scene_graph", lambda path: data)
    monkeypatch.setattr(planner, "build_room_json", lambda g, with_relations=True: {"table_0": {"contains": []}})
    client = RecordingClient()
    result = planner.plan("room.pkl", "the red mug", client, semantic_decoding_cfg={"yoloe_text_weights": "x.pt"})
    return client, result


def test_planner_offers_the_yoloe_tool_for_a_yoloe_graph(monkeypatch):
    client, result = _plan_with_space(monkeypatch, "yoloe")
    assert [t.__name__ for t in client.tools] == ["get_yoloe_similarity"]
    assert result.receptacle_id == "mug_2"


@pytest.mark.parametrize("space", ["clip", None])
def test_planner_turns_the_tool_off_for_a_graph_without_yoloe_embeddings(monkeypatch, space):
    client, result = _plan_with_space(monkeypatch, space)
    assert client.tools is None
    assert result.receptacle_id == "mug_2"


def test_tool_annotations_are_real_types_for_automatic_function_calling():
    # google-genai checks each argument with isinstance(value, annotation) before calling the tool: string
    # annotations (from `from __future__ import annotations`) made every Gemini call of the tool fail
    import inspect
    tool, _ = _fixture()
    params = inspect.signature(tool).parameters
    assert params["candidate_ids"].annotation == list[str]
    assert params["query"].annotation is str
