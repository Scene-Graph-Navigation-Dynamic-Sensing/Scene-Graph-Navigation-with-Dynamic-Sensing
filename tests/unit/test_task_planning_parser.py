from task_planning.planner import parse_response


def _raises(fn, exc_type=ValueError) -> bool:
    try:
        fn()
    except exc_type:
        return True
    return False


def test_parses_thought_and_receptacle_id():
    response = (
        'THOUGHT: The mug is listed inside desk_0, so navigate there.\n'
        'CALL: tool_navigate_to_receptacle("desk_0")'
    )
    thought, receptacle_id = parse_response(response, valid_receptacle_ids={"desk_0", "shelf_1"})
    assert receptacle_id == "desk_0"
    assert "mug" in thought


def test_multiline_thought_is_captured_up_to_call():
    response = (
        "THOUGHT: Two receptacles contain a cup: desk_0 and shelf_1.\n"
        "No colour/location was given, so I default to the desk.\n"
        'CALL: tool_navigate_to_receptacle("desk_0")'
    )
    thought, receptacle_id = parse_response(response, valid_receptacle_ids={"desk_0", "shelf_1"})
    assert receptacle_id == "desk_0"
    assert "Two receptacles" in thought
    assert "default to the desk" in thought


def test_namespaced_call_is_parsed():
    # Gemini namespaces the call when echoing it back in text with automatic
    # function calling enabled, e.g. "default_api.tool_navigate_to_..." --
    # seen in a real run, not hypothetical.
    response = 'CALL: default_api.tool_navigate_to_receptacle("floor_0")'
    thought, receptacle_id = parse_response(response, valid_receptacle_ids={"floor_0"})
    assert receptacle_id == "floor_0"
    assert thought == ""  # no THOUGHT: line in this response, and that's fine


def test_keyword_argument_call_is_parsed():
    # Also seen in a real run: keyword arg instead of positional, single quotes.
    response = "CALL: tool_navigate_to_receptacle(receptacle_id='forklift_0')"
    thought, receptacle_id = parse_response(response, valid_receptacle_ids={"forklift_0"})
    assert receptacle_id == "forklift_0"


def test_missing_call_line_raises():
    assert _raises(lambda: parse_response("THOUGHT: I don't know what to do.", valid_receptacle_ids={"desk_0"}))


def test_hallucinated_receptacle_id_raises():
    response = 'THOUGHT: made this up.\nCALL: tool_navigate_to_receptacle("nonexistent_99")'
    assert _raises(lambda: parse_response(response, valid_receptacle_ids={"desk_0", "shelf_1"}))


def test_rank_by_look_drops_the_verb_and_puts_the_best_match_first():
    import numpy as np

    from task_planning.planner import rank_by_look

    class Text:
        asked = []

        def embed_text(self, texts):
            self.asked += texts
            return np.array([[1.0, 0.0]])

    emb = {"vase_0": np.array([0.0, 1.0]), "vase_1": np.array([1.0, 0.1]), "floor_0": None}
    out = rank_by_look("go to the gold vase", emb, Text, {"vase_0": "vase", "vase_1": "vase", "floor_0": "floor"})
    assert Text.asked == ["the gold vase"]
    assert out.splitlines()[1].strip().startswith("vase_1 (vase)") and "floor_0" not in out
    assert rank_by_look("go to x", {}, Text, {}) == ""


def test_a_request_with_a_detail_keeps_only_the_answer():
    from task_planning.planner import one_if_detailed

    cls = {"vase_0": "vase", "vase_1": "vase", "coffee table_0": "coffee table", "coffee table_1": "coffee table"}
    vases, tables = ["vase_1", "vase_0"], ["coffee table_0", "coffee table_1"]
    assert one_if_detailed("go to the gold vase", vases, "vase_0", cls) == ["vase_0"]
    assert one_if_detailed("go to the vase", vases, "vase_0", cls) == vases
    assert one_if_detailed("find me a coffee table", tables, "coffee table_0", cls) == tables
    assert one_if_detailed("go to the gold vase", [], "vase_0", cls) == []


def test_other_names_takes_only_words_of_the_room_in_the_models_order():
    from task_planning.planner import other_names

    class Says:
        def __init__(self, text):
            self.text = text

        def generate(self, *_, **__):
            return self.text

    cls = {"handbag_0": "handbag", "bowl_0": "bowl", "bowl_1": "bowl", "door_0": "door"}
    assert other_names("go to the basket", cls, Says("NAMES: handbag, bucket, bowl")) == ["handbag_0", "bowl_0", "bowl_1"]
    assert other_names("go to the laptop", cls, Says("NAMES: none")) == []
    assert other_names("go to the laptop", cls, Says("I do not know")) == []


def test_looks_like_keeps_a_node_only_when_the_word_fits_its_appearance():
    import numpy as np

    from task_planning.planner import looks_like

    class Words:
        vec = {"basket": [0.9, 0.1], "laptop": [0.0, 1.0], "bag": [1.0, 0.0], "cup": [0.5, 0.5]}

        def embed_text(self, words):
            return np.array([self.vec[w] for w in words])

    node = {"handbag_0": np.array([1.0, 0.0]), "x_0": None}
    assert looks_like("go to the basket", ["handbag_0", "x_0"], node, Words(), ["bag", "cup", "laptop"], top=2) == ["handbag_0"]
    assert looks_like("go to the laptop", ["handbag_0"], node, Words(), ["bag", "cup", "basket"], top=2) == []


def test_colour_text_is_given_only_when_the_request_names_a_colour():
    from types import SimpleNamespace as NS
    from unittest import mock

    from task_planning.planner import colour_text

    floor = NS(node_id="floor_0")
    nodes = {"vase_0": NS(node_class="vase", parent=floor, parent_relation="on"),
             "vase_1": NS(node_class="vase", parent=floor, parent_relation="on")}
    data = {"scene_graph": NS(object_nodes=nodes), "voxel_map": {},
            "instance_objects": [{"class_id": "vase_0", "indexes": [1, 2]}, {"class_id": "vase_1", "indexes": [3, 99]}]}
    vmap = NS(indexes_colors_mapping_dict={1: [200, 150, 100], 2: [200, 150, 100], 3: [200, 200, 200]})
    with mock.patch("navigation.voxel_map.PersistedVoxelMap.from_dict", return_value=vmap):
        text = colour_text("go to the white pot on the floor", data, {"vase_0", "vase_1"})
        assert "vase_0 (vase), on floor_0: hue 30, saturation 0.50, brightness 0.78" in text
        assert "vase_1 (vase), on floor_0: hue 0, saturation 0.00" in text      # voxel 99 has no colour: left out
        assert "vase_0" not in colour_text("go to the white pot", data, {"vase_1"})
        assert colour_text("go to the stool", data, {"vase_0"}) == ""
        assert colour_text("go to the whiteboard", data, {"vase_0"}) == ""
