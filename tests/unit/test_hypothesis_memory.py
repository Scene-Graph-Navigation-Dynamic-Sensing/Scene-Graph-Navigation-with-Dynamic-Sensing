"""Hypotheses in the planner's memory (task_planning/hypothesis_memory.py): loading, the compact prompt, and the
search ranking that lets an unnamed thing of the right size be searched when the named instance is gone."""
import json

import pytest

from task_planning import hypothesis_memory as HM

HYPS = [
    {"id": "unknown_0", "kind": "anonymous", "centroid": [1, 1, 0.8], "extent": [0.1, 0.1, 0.1], "size_m": 0.1,
     "P": 0.9, "support": "table_0"},
    {"id": "unknown_1", "kind": "vanished", "centroid": [2, 2, 0.8], "extent": [0.2, 0.2, 0.2], "size_m": 0.2,
     "P": 0.05, "support": "shelf_1"},
    {"id": "appeared_0", "kind": "appeared", "centroid": [3, 1, 0.5], "extent": [0.25, 0.2, 0.05], "size_m": 0.25,
     "P": 0.8, "support": "tv_stand_2"},
    {"id": "unknown_2", "kind": "anonymous", "centroid": [0, 3, 0.4], "extent": [1.0, 0.5, 0.8], "size_m": 1.0,
     "P": 0.1, "support": "floor_0"},
]
ROOM = {"floor_0": {"class": "floor", "contains": [{"id": "table_0", "class": "table", "relation": "on"},
                                                    {"id": "shelf_1", "class": "shelf", "relation": "on"}]},
        "table_0": {"class": "table", "contains": [{"id": "books_3", "class": "books", "relation": "on",
                                                    "status": "stale", "last_seen_on": "shelf_1"}]}}


def test_load_and_as_nodes(tmp_path):
    sg = tmp_path / "scene.pkl"
    (tmp_path / "scene_hypotheses.json").write_text(json.dumps({"hypotheses": HYPS}))
    assert len(HM.load_hypotheses(sg)) == 4
    assert [h["id"] for h in HM.load_hypotheses(sg, kinds=("appeared",))] == ["appeared_0"]
    assert HM.load_hypotheses(tmp_path / "other.pkl") == []
    nodes = HM.as_nodes(HM.load_hypotheses(sg))
    assert set(nodes) == {"unknown_0", "appeared_0"}           # vanished and very unlikely ones are no place to go
    assert nodes["appeared_0"]["class"] == HM.UNKNOWN_CLASS and nodes["appeared_0"]["support"] == "tv_stand_2"


def test_compact_prompt_is_short_and_lists_changes():
    text = HM.compact_prompt(ROOM, relevant=["books_3"], hypotheses=HYPS[:3])
    assert "table_0 (table): 1 item" in text and "floor_0 (floor): 2 items" in text
    assert "books_3 (books) | on table_0 (table) | stale, last seen on shelf_1" in text
    assert "table_0 (table) | on floor_0" not in text                     # not relevant: not listed as an object
    assert "appeared_0: an unnamed object (~0.25 m) appeared on tv_stand_2 (P 0.80)" in text
    assert "is gone" in text
    assert HM.token_estimate(text) < HM.token_estimate(json.dumps(ROOM, indent=2)) * 3
    # a relevant receptacle says what it holds (the relation seen from its side)
    assert "table_0 (table) | on floor_0 (floor) | holds books_3 (books)" in HM.compact_prompt(ROOM, ["table_0"])


def test_relevant_ids_orders_and_filters():
    assert HM.relevant_ids({"a": 0.2, "b": None, "c": 0.5}, k=2) == ["c", "a"]
    assert HM.relevant_ids({"a": 0.2, "b": None, "c": 0.5}, k=3, min_score=0.3) == ["c"]


def test_size_prior_and_fit():
    assert HM.size_prior("Books") == 0.3 and HM.size_prior("white mug") == 0.10
    assert HM.size_prior("spaceship") == HM.DEFAULT_SIZE_M
    assert HM.size_fit(0.3, 0.3) == pytest.approx(1.0)
    assert HM.size_fit(0.6, 0.3) < 0.5 and HM.size_fit(0.15, 0.3) < 0.5
    assert HM.size_fit(0.6, 0.3) == pytest.approx(HM.size_fit(0.15, 0.3))


def test_rank_prefers_named_instance_then_a_fitting_unnamed_thing():
    named = {"books_3": {"class": "books", "centroid": [1, 1, 0.8]}, "table_0": {"class": "table", "centroid": [1, 1, 0.4]}}
    hyp = HM.as_nodes(HYPS)
    ranked = HM.rank_candidates("books", named, hyp, robot_xy=[0, 0])
    assert ranked[0]["id"] == "books_3"
    # the named books were searched and not found: the unnamed thing of book size comes next, before the cup-sized one
    ranked = HM.rank_candidates("books", named, hyp, robot_xy=[0, 0], searched=["books_3"])
    assert [c["id"] for c in ranked][:2] == ["appeared_0", "unknown_0"]


def test_rank_uses_similarity_and_receptacle_prior():
    named = {"table_0": {"class": "table", "centroid": [1, 1, 0.4]}}
    hyp = HM.as_nodes(HYPS)
    # a decoration (~0.18 m) could be either unnamed thing; by size alone the 0.25 m one is the better fit ...
    assert HM.rank_candidates("decoration", named, hyp)[0]["id"] == "appeared_0"
    # ... but when the 0.1 m one looks like a decoration, it goes first (kinds weighted equally here; by default an
    # anonymous thing, there before the change, counts less than one that appeared)
    sim = lambda ids: {i: (0.9 if i == "unknown_0" else None) for i in ids}
    same = {"anonymous": 1.0}
    assert HM.rank_candidates("decoration", named, hyp, similarity=sim, kind_weight=same)[0]["id"] == "unknown_0"
    assert HM.rank_candidates("decoration", named, hyp, similarity=sim)[0]["id"] == "appeared_0"
    # size still rules out a look-alike that cannot be the target: 0.1 m is not "books"
    assert HM.rank_candidates("books", named, hyp, similarity=sim)[0]["id"] == "appeared_0"
    ranked = HM.rank_candidates("cup", named, hyp, receptacle_prior={"table_0": 0.7}, kind_weight=same)
    ids = [c["id"] for c in ranked]
    assert "table_0" in ids and ids.index("unknown_0") < ids.index("appeared_0")  # cup-sized and on the likely table


def test_add_to_room_json_lists_unknowns_under_their_support():
    nodes = HM.as_nodes(HYPS)
    room = HM.add_to_room_json(ROOM, nodes)
    ids = {e["id"]: k for k, v in room.items() for e in v["contains"]}
    assert ids["unknown_0"] == "table_0"                 # its support is a receptacle
    assert ids["appeared_0"] == "floor_0"                # tv_stand_2 is not in this room: the root
    e = next(e for e in room["table_0"]["contains"] if e["id"] == "unknown_0")
    assert e["class"] == HM.UNKNOWN_CLASS and "seen, never recognised" in e["status"]
    assert len(ROOM["table_0"]["contains"]) == 1          # the input is not changed


def test_plural_class_match_and_appeared_before_anonymous():
    assert HM.class_match("books", "book") == 1.0 and HM.class_match("glass", "glass") == 1.0
    assert HM.class_match("books", "bookcase") == 0.0
    hyp = {"unknown_5": {"kind": "anonymous", "centroid": [0, 0, 0], "size_m": 0.3, "P": 1.0, "support": "floor_0"},
           "appeared_2": {"kind": "appeared", "centroid": [1, 0, 0], "size_m": 0.2, "P": 0.6, "support": "floor_0"}}
    assert HM.rank_candidates("books", {}, hyp)[0]["id"] == "appeared_2"


def test_appeared_region_smaller_than_target_is_not_penalised():
    hyp = {"appeared_0": {"kind": "appeared", "centroid": [0, 0, 0], "size_m": 0.08, "P": 0.8, "support": "floor_0"},
           "appeared_1": {"kind": "appeared", "centroid": [1, 0, 0], "size_m": 1.5, "P": 0.8, "support": "floor_0"}}
    r = HM.rank_candidates("lamp", {}, hyp)
    assert [c["id"] for c in r] == ["appeared_0", "appeared_1"] and r[0]["score"] == pytest.approx(0.8 * 0.5)


def test_named_candidate_at_a_vanished_place_is_searched_last():
    named = {"vase_0": {"class": "vase", "centroid": [1.0, 0.0, 0.8]},
             "vase_1": {"class": "vase", "centroid": [4.0, 0.0, 0.8]},
             "table_0": {"class": "table", "centroid": [1.0, 0.1, 0.4]}}
    hyps = [{"id": "vanished_region_0", "kind": "vanished", "centroid": [1.05, 0.0, 0.85], "size_m": 0.3, "P": 0.02},
            {"id": "unknown_3", "kind": "anonymous", "centroid": [6.0, 0.0, 0.5], "size_m": 0.3, "P": 0.9}]
    gone = HM.vanished_places(hyps)
    assert [g["id"] for g in gone] == ["vanished_region_0"]
    plain = HM.rank_candidates("vase", named, {}, receptacle_prior={"table_0": 0.3})
    assert plain[0]["id"] == "vase_0"                       # tie broken by insertion order: the stale one first
    ranked = HM.rank_candidates("vase", named, {}, receptacle_prior={"table_0": 0.3}, vanished=gone)
    ids = [c["id"] for c in ranked]
    assert ids[0] == "vase_1" and ranked[ids.index("vase_0")]["seen_gone"] == "vanished_region_0"
    assert "seen_gone" not in ranked[ids.index("table_0")]  # the receptacle under it is still there
    assert ids.index("vase_0") > ids.index("table_0")       # searched last, but still listed

    # seen this visit (covis: present or moved): not demoted
    ranked = HM.rank_candidates("vase", named, {}, receptacle_prior={"table_0": 0.3}, vanished=gone, fresh={"vase_0"})
    assert ranked[0]["id"] == "vase_0" and "seen_gone" not in ranked[0]


def test_fresh_ids_reads_the_last_visit(tmp_path):
    p = tmp_path / "s_dynamism.json"
    p.write_text(json.dumps({"visits": [{"t_days": 1.0}, {"t_days": 2.0}], "objects": {
        "lamp_1": {"history": [{"t": 1.0, "outcome": "present"}, {"t": 2.0, "outcome": "moved"}]},
        "vase_0": {"history": [{"t": 2.0, "outcome": "deferred"}]},
        "cup_0": {"history": [{"t": 1.0, "outcome": "present"}]}}}))
    assert HM.fresh_ids(p) == {"lamp_1"}
    assert HM.fresh_ids(tmp_path / "missing.json") == set()
