"""Graph updates during a session (covis_server --live_name): the graph worker ends on the newest decisions and saves
every finished build, and the detection-window budget can count over time instead of per decision."""
import sys
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2] / "dynamic_updates" / "covis_gate"
for p in (ROOT, ROOT / "online"):
    sys.path.insert(0, str(p))
UG = pytest.importorskip("update_graph")
observe = pytest.importorskip("observe")


class _Pool:
    """Runs nothing by itself: step() finishes the oldest task, as the one-process pool would."""

    def __init__(self):
        self.tasks, self.log = [], []

    def submit(self, fn, *args):
        f = Future()
        self.tasks.append((fn.__name__, args, f))
        return f

    def step(self):
        name, args, f = self.tasks.pop(0)
        self.log.append((name, args[0]))
        f.set_result({"removed": [k for k, v in args[0].items() if v == "removed"], "moved": {}, "added": [], "seconds": 0.0, "seconds_split": {}}
                     if name == "_graph_build" else {})


@pytest.fixture
def worker():
    w = UG.GraphWorker.__new__(UG.GraphWorker)
    w.pool, w.running, w.waiting, w.built_signature = _Pool(), None, None, None
    w.history, w.t0, w.live, w._live_save, w.live_versions = [], time.perf_counter(), None, None, []
    w.ready = Future()
    w.ready.set_result(True)
    return w


def _drain(w):
    while w.pool.tasks:
        w.pool.step()
        w.poll()


A, B = {"cup": "removed"}, {"cup": "present"}


def test_decisions_that_go_back_end_on_the_newest(worker):
    for d in (A, B, A):
        worker.request(d, None)
    _drain(worker)
    assert worker.pool.log[-1] == ("_graph_build", A)
    assert worker.built_signature == worker.signature(A, None)
    n = len(worker.pool.log)
    worker.request(A, None)                              # already built: nothing to do
    assert len(worker.pool.log) == n and not worker.pool.tasks


def test_live_saves_each_build_before_the_next_one_starts(worker):
    worker.go_live("room_live", "/sg")
    worker.request(A, None)
    worker.request(B, None)
    _drain(worker)
    assert [x[0] for x in worker.pool.log] == ["_graph_build", "_graph_save", "_graph_build", "_graph_save"]
    assert [v["version"] for v in worker.live_versions] == [1, 2]
    assert worker.live_versions[0]["removed"] == ["cup"] and worker.live_versions[1]["removed"] == []


def test_nothing_is_saved_without_live(worker):
    worker.request(A, None)
    _drain(worker)
    assert [x[0] for x in worker.pool.log] == ["_graph_build"] and worker.live_versions == []


def test_window_budget_over_time():
    m = observe.ObservationManager.__new__(observe.ObservationManager)
    m.cfg, m.windows_used = {"detect_window_budget_s": 0.0}, 7
    now = time.perf_counter()
    m._window_times = [now - 100, now - 5, now - 1]
    assert m._windows_spent() == 7                       # per decision, as before
    m.cfg["detect_window_budget_s"] = 60.0
    assert m._windows_spent() == 2


def test_nearby_map_answers_like_a_tree_over_the_whole_map():
    rng = np.random.default_rng(0)
    pts, owner = rng.random((40000, 3)) * [4, 3, 2], rng.integers(-1, 6, 40000)
    near = observe.NearbyMap(pts, owner)
    queries = [rng.random((200, 3)) * 0.3 + c for c in ([1, 1, 1], [3.8, 2.8, 0.1], [9, 9, 9])]
    for absent in ([], [2, 4]):
        full = cKDTree(pts[~np.isin(owner, absent)])
        part = near.tree(queries, 0.05, absent)
        assert part.n < full.n / 5
        for q in queries:
            a, _ = full.query(q, distance_upper_bound=0.05)
            b, _ = part.query(q, distance_upper_bound=0.05)
            assert np.array_equal(a, b)
