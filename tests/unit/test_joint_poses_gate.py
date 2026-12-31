import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "dynamic"))
from joint_poses import believable, consensus, count_jumps  # noqa: E402


def test_look_alike_places_are_left_out_even_when_they_are_most_pairs():
    e = np.array([0.03, 0.04, 0.05, 0.06, 1.2, 2.0, 0.7, 3.1, 2.2, 0.9])
    assert believable(e).tolist() == [True] * 4 + [False] * 6
    big = np.array([0.2, 0.25, 0.3, 0.33, 0.5])          # a visit that really is far off keeps its pairs
    assert believable(big).all() and believable(np.array([0.001, 0.05, 0.001, 0.001])).all() and len(believable(np.array([]))) == 0


def shifts(edges):                                       # two "frames" on a line; an edge says where one of them is
    return np.array([np.mean([v for k, v in edges if k == f] or [0.0]) for f in (0, 1)])


def test_a_real_jump_is_kept_and_scattered_wrong_pairs_are_not():
    error = lambda e, P: abs(P[e[0]] - e[1])
    jump = [(0, 0.02)] * 9 + [(1, 2.9)] * 8              # frame 1 jumped: its pairs agree with each other
    assert np.allclose(consensus(jump, shifts, error, np.zeros(2)), [0.02, 2.9])
    wrong = [(0, 0.02)] * 9 + [(1, 0.03)] * 5 + [(1, 3.0), (1, -2.0), (1, 4.5)]
    assert np.allclose(consensus(wrong, shifts, error, np.zeros(2)), [0.02, 0.03])


def test_jumps_are_counted_and_have_to_be_worth_it():
    P0 = np.tile(np.eye(4), (6, 1, 1)); P0[:, 0, 3] = np.arange(6) * 0.1
    P = P0.copy(); P[3:, 0, 3] += 2.9
    odo = [(i, i + 1) for i in range(5)]
    assert count_jumps(P, P0, odo) == 1 and count_jumps(P0, P0, odo) == 0
    error = lambda e, X: abs(X[e[0]] - e[1])
    few = [(0, 0.02)] * 9 + [(1, 0.03)] * 2 + [(1, 3.0)] * 5      # five look-alike pairs do not make a jump
    assert np.allclose(consensus(few, shifts, error, np.zeros(2), jumps=lambda X: int(abs(X[1]) > 0.15)), [0.02, 0.03])
