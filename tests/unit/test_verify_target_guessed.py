"""scripts/verify_target.py --guessed: a memory node the planner only guessed at (the jar "is" vase_0) must not rule
the target out where something appeared, and a find away from those places waits (H3 layout h3bL0, 2026-12-23)."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import scripts.verify_target as vt
from task_planning.object_search import localize, near_regions

K, POSE = (100.0, 100.0, 80.0, 60.0), (0.0, 0.0, 0.0, 0.4)
DEPTH, BOX = np.full((120, 160), 1.5, np.float32), np.array([70.0, 50.0, 90.0, 70.0])
WORDS = ["jar", "vase", "chair"]        # one axis each; the 4th tells the remembered vase from this jar
OTHER = np.eye(5, dtype=np.float32)


def look(name):
    """An embedding with that name which does not look like vase_0, or vase_0's own."""
    e = {"vase_0": OTHER[1] + 0.3 * OTHER[3], "another vase": OTHER[1] + OTHER[4]}.get(name)
    e = OTHER[WORDS.index(name)] + 0.3 * OTHER[4] if e is None else e
    return (e / np.linalg.norm(e)).astype(np.float32)


class Embedder:
    space = "yoloe"

    def embed_text(self, names):
        return np.stack([OTHER[WORDS.index(n)] if n in WORDS else -OTHER[3] for n in names])

    def embed_crops(self, crops):
        return np.stack(crops)


@pytest.fixture
def run(tmp_path, monkeypatch):
    frames = tmp_path / "rec" / "frames"
    frames.mkdir(parents=True)
    names = [f"{i:06d}.jpg" for i in range(3)]
    for n in names:
        Image.new("RGB", (160, 120)).save(frames / n)
    emb = {"vase_0": OTHER[1] + 0.3 * OTHER[3], "chair_0": OTHER[2] + 0.9 * OTHER[4],
           "stool_0": OTHER[1] + OTHER[4]}
    monkeypatch.setattr(vt, "ensure_dovsg_importable", lambda root: None)
    monkeypatch.setattr(vt, "load_views", lambda d, n: (K, (160, 120), {x: (POSE, DEPTH) for x in names}))
    monkeypatch.setattr(vt, "load_graph", lambda p: ({"vase_0": "vase", "chair_0": "chair",
                                                             "stool_0": "stool"}, {}, emb, "yoloe", set()))
    where = localize([(POSE, DEPTH, BOX)], K)

    def go(seen, *extra):
        det = SimpleNamespace(detect=lambda rgb: [SimpleNamespace(embedding=look(seen), bbox=BOX, mask=None)])
        monkeypatch.setattr(vt, "load_models", lambda cfg, space: (det, Embedder(), None))
        out = tmp_path / "v.json"
        monkeypatch.setattr(sys, "argv", ["v", "--frames_dir", str(frames), "--target", "jar", "--scene_graph", "x", "--target_nodes",
                                          "vase_0", "--out_json", str(out), *extra])
        return vt.main(), json.loads(out.read_text())

    go.at = ",".join(str(round(float(v), 3)) for v in where)
    go.away = ",".join(str(round(float(v), 3)) for v in where + [2.0, 0.0, 0.0])
    return go


def test_the_guess_refuses_the_jar_without_the_flag(run):
    rc, v = run("jar")
    assert rc == 3 and v["candidates"][0]["why"] == "name match, instance mismatch"


def test_name_at_an_appeared_region_is_enough(run):
    rc, v = run("jar", "--guessed", f"--regions={run.away};{run.at}")
    assert rc == 0 and v["target_xyz"] == pytest.approx([float(x) for x in run.at.split(",")], abs=0.01)


def test_at_a_region_the_guess_counts_but_another_of_its_name_does_not(run):
    assert run("vase_0", "--guessed", f"--regions={run.at}")[0] == 0        # the guess was right
    rc, v = run("another vase", "--guessed", f"--regions={run.at}")         # asked for a jar, some vase appeared
    assert rc == 3 and "deferred_xyz" not in v


def test_away_from_the_regions_nothing_is_accepted_or_walked_to(run):
    rc, v = run("jar", "--guessed", f"--regions={run.away}")
    assert rc == 3 and v["candidates"] == []


def test_regions_do_nothing_for_a_known_target(run):
    assert run("jar", f"--regions={run.at}")[0] == 3


def test_a_rejected_place_stays_rejected(run):
    assert run("jar", "--guessed", f"--regions={run.at}", f"--rejected={run.at}")[0] == 3


def test_a_find_away_from_the_regions_waits_until_the_last_place(run):
    rc, v = run("jar", "--guessed", "--no_instance_match", f"--regions={run.away}")
    assert rc == 3 and v["deferred_xyz"] == pytest.approx([float(x) for x in run.at.split(",")], abs=0.01)
    assert run("jar", "--guessed", "--no_instance_match", f"--regions={run.away}", "--accept_anywhere")[0] == 0
    assert run("jar", "--guessed", "--no_instance_match")[0] == 0        # no region left


def test_near_regions_radius_and_height():
    g = [(np.array([0.0, 0.0, 0.2]), 3), (np.array([0.31, 0.0, 0.2]), 2), (np.array([0.0, 0.0, 0.9]), 1)]
    assert [n for _, n in near_regions(g, [np.array([0.0, 0.0, 0.2])])] == [3]


def test_a_lower_name_threshold_counts_at_the_regions_only(run, monkeypatch):
    monkeypatch.setattr(vt, "target_probs", lambda emb, text, logit_scale=100.0, must_win=True:
                        np.zeros(len(emb), np.float32) if must_win else np.full(len(emb), 0.35, np.float32))    # another name wins
    assert run("jar", "--guessed", f"--regions={run.at}")[0] == 3
    assert run("jar", "--guessed", f"--regions={run.at}", "--region_prob", "0.3")[0] == 0
    assert run("jar", "--guessed", f"--regions={run.at}", "--region_prob", "0.4")[0] == 3
    assert run("jar", "--guessed", f"--regions={run.away}", "--region_prob", "0.3")[0] == 3


def test_the_second_model_must_agree(run, monkeypatch):
    seen = {}

    def model(p):
        class Second:
            def __init__(self, tag, classes, crop_m):
                self.crop_m = crop_m
                seen["classes"] = classes

            def __call__(self, rgb, windows):
                return np.full(len(windows), p)
        return Second
    args = ("jar", "--guessed", f"--regions={run.at}")
    assert run(*args)[0] == 0
    monkeypatch.setattr(vt, "SecondOpinion", model(0.9))
    assert run(*args, "--second_model", "m")[0] == 0 and seen["classes"][0] == "jar"
    monkeypatch.setattr(vt, "SecondOpinion", model(0.1))
    rc, out = run(*args, "--second_model", "m")[:2]
    assert rc == 3 and not out["found"] and out["second_opinion"]["refused"] == out["second_opinion"]["asked"] > 0
    assert run(*args, "--second_model", "m", "--accept_anywhere")[0] == 3


def test_the_window_has_a_real_size():
    from task_planning.second_opinion import object_window
    assert object_window((100, 100, 110, 120), 2.0, 400, (640, 360), 0.5) == (55, 60, 155, 160)      # 0.5 m at 2 m: 100 px
    assert object_window((0, 0, 300, 200), 2.0, 400, (640, 360), 0.5) == (0, 0, 300, 250)             # never less than the box


def test_a_full_gpu_moves_the_second_model_to_the_cpu(monkeypatch):
    from types import SimpleNamespace as NS
    from task_planning.second_opinion import SecondOpinion

    class Full(Exception):
        pass
    fake, loads = NS(OutOfMemoryError=Full, cuda=NS(empty_cache=lambda: None)), []

    def load(self, device):
        loads.append(device)
        if device == "cuda" and full["load"]:
            raise Full
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(SecondOpinion, "_load", load)
    full = {"load": True}
    SecondOpinion("m", ["jar"])
    assert loads == ["cuda", "cpu"]
    full["load"] = False
    s, calls = SecondOpinion("m", ["jar"]), []

    def judge():
        calls.append(1)
        if len(calls) == 1:
            raise Full
        return "ok"
    assert s._or_cpu(judge) == "ok" and loads[-1] == "cpu"
