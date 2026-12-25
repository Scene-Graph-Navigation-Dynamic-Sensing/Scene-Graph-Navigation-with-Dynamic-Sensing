"""task_planning.planner.other_names: one answer per question (OTHER_NAMES_CACHE)."""
import json

from task_planning import planner


class FakeGemini:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def generate(self, system, user, temperature=0.0):
        self.calls += 1
        return self.answers.pop(0)


CLASSES = {"handbag_0": "handbag", "bowl_0": "bowl", "vase_0": "vase"}


def test_second_question_gets_the_first_answer(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(cache))
    g = FakeGemini(["NAMES: handbag, bowl", "NAMES: bowl, handbag"])
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0", "bowl_0"]
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0", "bowl_0"]
    assert g.calls == 1
    assert list(json.loads(cache.read_text()).values()) == ["NAMES: handbag, bowl"]


def test_other_words_are_another_question(tmp_path, monkeypatch):
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(tmp_path / "cache.json"))
    g = FakeGemini(["NAMES: handbag", "NAMES: bowl"])
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]
    assert planner.other_names("go to the basket", CLASSES | {"carpet_0": "carpet"}, g) == ["bowl_0"]
    assert g.calls == 2


def test_empty_answer_is_not_kept_and_off_asks_every_time(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(cache))
    g = FakeGemini(["NAMES:", "NAMES: handbag"])
    assert planner.other_names("go to the basket", CLASSES, g) == []
    assert not cache.exists()
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]

    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", "off")
    g = FakeGemini(["NAMES: bowl", "NAMES: vase"])
    assert planner.other_names("go to the basket", CLASSES, g) == ["bowl_0"]
    assert planner.other_names("go to the basket", CLASSES, g) == ["vase_0"]
