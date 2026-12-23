"""The success rule of the H3 search trials (evaluation/dynamic/h3_isaac_trials.py), on layout 1's true positions."""
from evaluation.dynamic.h3_isaac_trials import first_look, judge, look_places, thin

TRUTH = {"plant_stand_55": [3.874, 0.995], "vase_45": [4.61, 0.43], "chair_73": [5.699, 1.492], "chair_74": [5.696, 0.506]}


def test_a_find_on_another_object_is_no_success():
    assert not judge([3.908, 0.994, 0.753], TRUTH, ("vase_45",), 1.0)       # counted as a success by distance alone


def test_a_find_at_the_target_is():
    assert judge([4.5, 0.45, 0.17], TRUTH, ("vase_45",), 0.6)
    assert not judge([4.61, -0.43, 0.17], TRUTH, ("vase_45",), 0.6)         # nearest, but too far away


def test_either_of_two_equal_objects_counts():
    assert judge([5.611, 0.508, 0.523], TRUTH, ("chair_73", "chair_74"), 0.6)
    assert not judge([5.611, 0.508, 0.523], TRUTH, ("chair_73",), 1.0)


def test_a_small_object_beside_the_target_does_not_overrule_it():
    truth = {**TRUTH, "book_90": [5.21, 0.5]}
    assert judge([5.442, 0.877, 0.532], truth, ("chair_73", "chair_74"), 0.6)       # chair 0.45 m, book 0.44 m away


def test_only_search_frames_are_thinned():
    names = [f"{i:06d}.jpg" for i in range(30)] + ["frames.csv"]
    assert thin("/x/search_a_1/frames", names) == {f"{i:06d}.jpg" for i in range(30) if i % 20}
    assert thin("/x/explore_a_00/frames", names) == set() and thin("/x/search_a_1", ["verify.json"]) == set()


def test_nothing_found():
    assert not judge(None, TRUTH, ("vase_45",), 0.6) and not judge([], TRUTH, ("vase_45",), 0.6)


def test_reaching_the_target_is_counted_apart_from_reporting_it(tmp_path):
    for name, xy in (("search_a_1", (0.0, 0.0)), ("search_a_2", (4.0, 1.4)), ("explore_a_00", (4.6, 0.4))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "frames.csv").write_text(f"frame,stamp,x,y,yaw\n0,1.0,{xy[0]},{xy[1]},0\n")
    looks = look_places(tmp_path, {"search_a_2", "search_a_1", "explore_a_00"})
    assert looks == [[0.0, 0.0], [4.0, 1.4]]
    assert first_look(looks, TRUTH, ("vase_45",), 1.5) == 2
    assert first_look(looks, TRUTH, ("chair_74",), 1.5) is None
    assert first_look(look_places(tmp_path, {"search_gone"}), TRUTH, ("vase_45",), 1.5) is None


def test_a_refused_spot_is_swapped_for_the_nearest_free_one(monkeypatch, tmp_path):
    import random
    from evaluation.dynamic import h3_isaac_trials as H
    calls = []

    def mover(args, log):
        calls.append(args)
        oid = args.split("--move ")[1].split("=")[0]
        if "=3.00,2.00," in args:
            return f"{oid} (1, 1) -> (3, 2)\nmoved 1, failed 0"
        return f"skip: {oid}: nearest point with room: --move {oid}=3.0,2.0,-174  (or add --force)\nnothing to move"
    monkeypatch.setattr(H, "mover", mover)
    cells = [{"x": 3.0, "y": 2.0}, {"x": 4.0, "y": 2.0}]
    got = H.place(["basket_75", "stool_39"], random.Random(0), {"stool_39": (6, 0), "basket_75": (6, 0)}, cells, tmp_path / "l")
    assert got == {"stool_39": (3.0, 2.0, -174.0)}          # first, and the basket may not go within 0.6 m of it
    assert "stool_39" in calls[0]
    monkeypatch.setattr(H, "mover", lambda a, l: mover(a, l).replace("3.0,2.0", "5.0,2.0"))
    assert H.place(["stool_39"], random.Random(0), {"stool_39": (6, 0)}, [{"x": 4.0, "y": 2.0}], tmp_path / "l") == {}


def test_the_sim_is_ready_only_after_this_restart():
    from evaluation.dynamic.h3_isaac_trials import sim_ready
    since = "2026-12-23T14:06:51"
    old = "2026-12-23T13:50:24.79Z [ObjectMover] 46 movable objects, 9 static\r\n"
    assert not sim_ready(old, since) and not sim_ready("", since)
    assert sim_ready(old + "2026-12-23T14:08:24.79Z \rStep time: 1ms[ObjectMover] 46 movable objects, 9 static\r\n", since)
    assert sim_ready("2026-12-23T14:08:24.79Z [ObjectMover]   book_92      /World/Replica/book_92\r\n", since)
    assert not sim_ready("2026-12-23T14:08:24.79Z [ObjectMover] no movable objects under /World yet (try 3)\n", since)
    assert not sim_ready("2026-12-23T14:09:24.79Z [ObjectMover] request ed9e: moved 2, failed 0\n", since)
