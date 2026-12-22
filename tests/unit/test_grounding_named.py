"""The grounding benchmark's second score: the object on the MATCHES line."""
from evaluation.grounding.ground_3rscan import make_report, named_objects


def test_the_object_counts_when_call_is_its_furniture():
    a = 'THOUGHT: the pillow 26 is on bed 8\nMATCHES: [26]\nCALL: tool_navigate_to_receptacle("8")'
    assert named_objects(a, {"8", "26"}) == ["26"]
    assert named_objects("MATCHES: 26, 24, 99", {"26", "24"}) == ["26", "24"]
    assert named_objects("MATCHES: none", {"26"}) == [] and named_objects("CALL: x", {"26"}) == []


def test_both_scores_are_reported():
    q = {"scan": "s", "query": "q", "target": "26", "n_same": 2, "graph_has": True, "phrase": "on"}
    rows = [{**q, "mode": m, "correct": False, "correct_named": True, "prompt_tokens": 5} for m in ("names", "relations")]
    text = make_report([q], rows, "m")
    assert "0% (0/1)" in text.split("MATCHES line")[0] and "100% (1/1)" in text.split("MATCHES line")[1]
