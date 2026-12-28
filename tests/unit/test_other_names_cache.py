"""task_planning.planner.other_names: one answer per question (OTHER_NAMES_CACHE)."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from task_planning import planner


class FakeGemini:
    def __init__(self, answers, model="test-model"):
        self.answers = list(answers)
        self.calls = 0
        self.model = model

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


@pytest.mark.parametrize("answer", ["NAMES: none", "NAMES: wardrobe", "unrecognized format"])
def test_unusable_answers_are_not_cached(tmp_path, monkeypatch, answer):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(cache))
    g = FakeGemini([answer, "NAMES: handbag"])
    assert planner.other_names("go to the basket", CLASSES, g) == []
    assert not cache.exists()
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]


@pytest.mark.parametrize("contents", ["{", "null"])
def test_bad_cache_is_treated_as_a_miss(tmp_path, monkeypatch, contents):
    cache = tmp_path / "cache.json"
    cache.write_text(contents)
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(cache))
    g = FakeGemini(["NAMES: handbag"])
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]
    assert g.calls == 1


def test_failed_cache_write_keeps_the_live_answer(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.touch()
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(parent / "cache.json"))
    assert planner.other_names("go to the basket", CLASSES, FakeGemini(["NAMES: handbag"])) == ["handbag_0"]


def test_cache_is_scoped_to_provider_model_and_prompt(tmp_path, monkeypatch):
    class LocalModel(FakeGemini):
        pass

    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(tmp_path / "cache.json"))
    g = FakeGemini(["NAMES: handbag"], model="first")
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]
    g = FakeGemini(["NAMES: bowl"], model="second")
    assert planner.other_names("go to the basket", CLASSES, g) == ["bowl_0"]
    local = LocalModel(["NAMES: vase"], model="second")
    assert planner.other_names("go to the basket", CLASSES, local) == ["vase_0"]
    monkeypatch.setattr(planner, "NAMES_PROMPT", "A revised prompt")
    g = FakeGemini(["NAMES: handbag"], model="second")
    assert planner.other_names("go to the basket", CLASSES, g) == ["handbag_0"]


@pytest.mark.parametrize("commands", [
    ("go to the basket", "go to the container"),
    ("go to the basket", "go to the basket"),
])
def test_parallel_cache_misses_preserve_existing_answers(tmp_path, monkeypatch, commands):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(cache))
    both_calling = Barrier(2, timeout=5)

    class ConcurrentModel(FakeGemini):
        def generate(self, *args, **kwargs):
            both_calling.wait()
            return super().generate(*args, **kwargs)

    clients = [ConcurrentModel(["NAMES: handbag"]), ConcurrentModel(["NAMES: bowl"])]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(planner.other_names, command, CLASSES, client)
                   for command, client in zip(commands, clients)]
        first, second = [future.result() for future in futures]

    assert len(json.loads(cache.read_text())) == len(set(commands))
    if commands[0] == commands[1]:
        assert first == second
    else:
        assert (first, second) == (["handbag_0"], ["bowl_0"])
