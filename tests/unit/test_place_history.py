from copy import deepcopy
from types import SimpleNamespace as NS

from scene_graph.storage.place_history import invalidate_edges, record_detected_moves, record_move
from task_planning.scene_memory import build_room_json


def scene():
    floor = NS(node_id="floor", node_class="floor", children={})
    pot = NS(node_id="pot", node_class="pot", children={}, parent=floor, parent_relation="on")
    floor.children["pot"] = pot
    return NS(root=floor, object_nodes={"floor": floor, "pot": pot},
              next_to=[{"a": "flower", "b": "pot"}],
              relations=[{"subject": "pot", "predicate": "on", "object": "table"}])


def test_distinct_places_are_separate_from_current_relations():
    before = scene()
    after = deepcopy(before)
    invalidate_edges(after, {"pot"})
    obj = dict(class_id="pot", moved_from=[0, 0, 0], moved_to=[2, 0, 0])
    record_detected_moves(before, after, [obj], {"pot": "moved"}, {"place_history": True})
    assert not hasattr(before, "place_history")
    record_move(after, "pot", [2, 0, 0], [2.01, 0, 0], {}, "verification")
    assert len(after.place_history["pot"]) == 1
    entry = build_room_json(after)["floor"]["contains"][0]
    assert "also" not in entry
    assert entry["previous_place"]["also"] == ["next to flower", "on table"]
    assert "previous_place" not in build_room_json(after, False)["floor"]["contains"][0]
    record_move(after, "pot", [2, 0, 0], [3, 0, 0], {"support": "desk"}, "verification")
    assert len(after.place_history["pot"]) == 2
    assert build_room_json(after)["floor"]["contains"][0]["previous_place"] == {"support": "desk"}


def test_no_replay_of_old_move_metadata():
    before = scene()
    after = deepcopy(before)
    obj = dict(class_id="pot", moved_from=[0, 0, 0], moved_to=[2, 0, 0])
    record_detected_moves(before, after, [obj], {"pot": "moved"}, {})
    record_detected_moves(before, after, [obj], {"pot": "present"}, {"place_history": True})
    assert not hasattr(after, "place_history")


def test_invalidate_bidirectional_and_duplicate_edges():
    g = scene()
    keep = {"subject": "cup", "predicate": "on", "object": "desk"}
    g.relations.extend([keep, {"subject": "cup", "predicate": "above", "object": "duplicate"}])
    g.relations_geometric = list(g.relations)
    g.object_status = {"pot": "stale", "cup": "stale"}
    invalidate_edges(g, {"pot", "duplicate"})
    assert g.relations == g.relations_geometric == [keep]
    assert g.next_to == [] and g.object_status == {"cup": "stale"}


def test_verification_keeps_current_edges_only_for_refinements(tmp_path):
    from scripts.memory_write_back import save

    for moved in (True, False):
        graph = scene()
        graph.next_to.append({"a": "flower", "b": "duplicate"})
        graph.object_status = {"pot": "stale"}
        dst = str(tmp_path / f"{moved}.pkl")
        save({"scene_graph": graph}, "pot", [0, 0, 0], [float(moved), 0, 0],
             False, ["duplicate"], "original.pkl", dst, moved=moved)
        assert graph.next_to == ([] if moved else [{"a": "flower", "b": "pot"}])
        assert bool(graph.relations) != moved
        assert not graph.object_status
