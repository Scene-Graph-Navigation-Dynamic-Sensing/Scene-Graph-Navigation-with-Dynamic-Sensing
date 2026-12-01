from task_planning.scene_memory import build_room_json


class FakeNode:
    def __init__(self, node_id, node_class, children=None, relation="on"):
        self.node_id = node_id
        self.node_class = node_class
        self.children = children or {}
        self.parent_relation = relation


class FakeSceneGraph:
    def __init__(self, root):
        self.root = root


def test_leaf_nodes_are_not_receptacles():
    mouse = FakeNode("computer_mouse_0", "computer mouse")
    floor = FakeNode("floor_0", "floor", {"computer_mouse_0": mouse})
    room = build_room_json(FakeSceneGraph(floor), with_relations=False)

    assert "floor_0" in room
    assert "computer_mouse_0" not in room  # no children -> not a receptacle
    assert room["floor_0"]["contains"] == [{"id": "computer_mouse_0", "class": "computer mouse"}]


def test_only_direct_children_go_in_contains():
    book = FakeNode("book_0", "book")
    shelf = FakeNode("shelf_0", "shelf", {"book_0": book})
    desk = FakeNode("desk_0", "desk", {"shelf_0": shelf})
    floor = FakeNode("floor_0", "floor", {"desk_0": desk})
    room = build_room_json(FakeSceneGraph(floor), with_relations=False)

    # desk's contains lists shelf_0 directly, not book_0 (a grandchild)
    assert room["desk_0"]["contains"] == [{"id": "shelf_0", "class": "shelf"}]
    # shelf gets its own top-level entry since it has children too
    assert room["shelf_0"]["contains"] == [{"id": "book_0", "class": "book"}]


def test_empty_scene_has_no_receptacles_besides_floor_if_it_has_children():
    floor = FakeNode("floor_0", "floor")  # no children at all
    room = build_room_json(FakeSceneGraph(floor), with_relations=False)
    assert room == {}


def test_relations_side_edges_and_stale_status_are_listed():
    cup0, cup1 = FakeNode("cup_0", "cup"), FakeNode("cup_1", "cup")
    laptop = FakeNode("laptop_0", "laptop", {"cup_0": cup0})
    table = FakeNode("table_0", "table", {"laptop_0": laptop, "cup_1": cup1})
    floor = FakeNode("floor_0", "floor", {"table_0": table}, relation=None)
    graph = FakeSceneGraph(floor)
    graph.next_to = [{"a": "cup_1", "b": "laptop_0", "gap_m": 0.1}]
    graph.relations = [{"subject": "cup_1", "predicate": "attached to", "object": "wall_0"}]
    graph.walls = [{"id": "wall_0"}]
    graph.object_status, graph.last_parent = {"cup_0": "stale"}, {"cup_0": "laptop_0"}
    room = build_room_json(graph)
    assert list(room) == ["floor_0", "table_0", "laptop_0"]
    assert room["laptop_0"]["contains"] == [{"id": "cup_0", "class": "cup", "relation": "on", "status": "stale",
                                             "last_seen_on": "laptop_0"}]
    cup = next(c for c in room["table_0"]["contains"] if c["id"] == "cup_1")
    assert cup["also"] == ["next to laptop_0 (laptop)", "attached to wall_0 (wall)"]
    laptop_entry = next(c for c in room["table_0"]["contains"] if c["id"] == "laptop_0")
    assert laptop_entry["also"] == ["next to cup_1 (cup)"]
    assert build_room_json(graph, with_relations=False)["table_0"]["contains"] == [
        {"id": "laptop_0", "class": "laptop"}, {"id": "cup_1", "class": "cup"}]
