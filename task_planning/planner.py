"""Orchestrates a single task-planning query: load a saved scene graph, ask
Gemini which receptacle a human command targets, and resolve that into a
concrete navigation point using the centroids persisted by
scene_graph/storage/serializer.py.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from scene_graph.storage.missing_objects import node_colours
from scene_graph.storage.serializer import load_scene_graph
from task_planning.yoloe_similarity_tool import make_yoloe_similarity_tool
from task_planning.gemini_client import GeminiClient
from task_planning.object_search import mark_searched
from task_planning.prompts import COLOUR_NOTE, MISSING_NOTE, NAMES_PROMPT, SYSTEM_PROMPT, USER_TEMPLATE
from task_planning.scene_memory import build_room_json

logger = logging.getLogger(__name__)
VOCAB_FILE = Path(__file__).resolve().parents[1] / "configs" / "vocab" / "indoor_objects.txt"

# Gemini's exact echo format varies in practice (seen both, not hypothetical):
#   default_api.tool_navigate_to_receptacle("forklift_0")   -- namespaced, positional
#   tool_navigate_to_receptacle(receptacle_id='forklift_0')  -- bare, keyword arg
# so both an optional dotted namespace prefix and an optional `receptacle_id=`
# keyword before the quoted value are tolerated.
_CALL_RE = re.compile(
    r'CALL:\s*(?:[\w.]+\.)?tool_navigate_to_receptacle\(\s*(?:receptacle_id\s*=\s*)?["\']([^"\']+)["\']\s*\)'
)
_THOUGHT_RE = re.compile(r'THOUGHT:\s*(.*?)(?:\nMATCHES:|\nCALL:|\Z)', re.DOTALL)
_MATCHES_RE = re.compile(r'^\W*MATCHES:\s*(.*)$', re.MULTILINE)

_COLOUR_RE = re.compile(
    r"\b(white|black|gr[ae]y|silver|gold|golden|yellow|orange|red|pink|purple|violet|blue|green|brown|beige|cream|"
    r"colou?red|colou?rful)\b", re.IGNORECASE)


@dataclass
class TaskPlan:
    command: str
    room: str
    receptacle_id: str
    receptacle_class: str
    navigation_target: list[float] | None
    thought: str
    raw_response: str
    target_ids: list[str] = field(default_factory=list)     # nodes that are the target itself (parse_matches())
    target_guessed: bool = False    # no target_id has the requested name (or there is none): what they look like must
    #                                 not rule the target out (scripts/verify_target.py --guessed)
    regions: dict = field(default_factory=dict)     # appeared regions not searched yet, {id: centroid}, when the
    #                                                 memory has no place for the target under its own name

    def to_dict(self) -> dict:
        return asdict(self)


def parse_response(response: str, valid_receptacle_ids) -> tuple[str, str]:
    """Returns (thought, receptacle_id). Raises ValueError if the response
    doesn't match the expected format or names a receptacle_id that isn't
    actually in the graph (a hallucinated id) -- never silently proceeds."""
    call_match = _CALL_RE.search(response)
    if not call_match:
        raise ValueError(f"Could not find a CALL: tool_navigate_to_receptacle(...) line in response: {response!r}")
    receptacle_id = call_match.group(1)

    if receptacle_id not in valid_receptacle_ids:
        raise ValueError(
            f"Gemini returned an unknown receptacle_id {receptacle_id!r} -- "
            f"not one of the graph's actual node ids."
        )

    thought_match = _THOUGHT_RE.search(response)
    thought = thought_match.group(1).strip() if thought_match else ""

    return thought, receptacle_id


def parse_matches(response: str, node_ids, answer: str, missing=()) -> list[str]:
    """The nodes the model says are the requested object itself, not a place it may be at. Empty when it names
    none, when the line is missing, or when its own answer is not among them (then the two lines disagree and
    the answer may be only a place). missing: ids of missing objects; they have no place, so the answer is only a
    place to look for them."""
    m = _MATCHES_RE.search(response)
    ids = [i for i in re.findall(r"[^,\[\]\"'`]+", m.group(1)) if i.strip()] if m else []
    ids = list(dict.fromkeys(i.strip() for i in ids if i.strip() in set(node_ids) | set(missing)))
    return ids if answer in ids else [i for i in ids if i in set(missing)]


_VERB_RE = re.compile(r"^\s*(please\s+)?(go|walk|navigate|move|drive)\s+to\s+|^\s*(please\s+)?"
                      r"(find|get|fetch|bring|take|locate|look for|search for)\s+(me\s+)?", re.IGNORECASE)


_PLACE_RE = re.compile(r"\b(next to|in front of|near|beside|by|on|in|at|under|behind|with|from|of|to|that|which|"
                       r"where|between|above|below|inside)\b.*", re.IGNORECASE)
# words for one thing: a memory that says "couch" does know the sofa
_SAME_NAME = ({"sofa", "couch"}, {"tv", "television"}, {"pillow", "cushion"}, {"cup", "mug"}, {"nightstand", "bedside table"},
              {"ottoman", "footstool"}, {"fridge", "refrigerator"}, {"rug", "carpet"})


def wanted_name(command: str) -> str:
    """The requested thing's own name: "go to the white pot next to the flowers" -> "white pot"."""
    q = _VERB_RE.sub("", command.splitlines()[0].lower()).strip(" .?!")
    q = re.sub(r"^(the|a|an|my|some|any)\s+", "", q)
    return _PLACE_RE.sub("", q).strip() or q


def is_called(name: str, node_class: str) -> bool:
    """Whether a memory class is the requested name, not a guess at it: the same last word (the kind of thing:
    "ceramic jar" is a "jar", a "flower pot" is no "flower") or a synonym of it. "basket" and "handbag" are not."""
    def words(s):
        return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in s.lower().split()]
    a, b = words(name), words(node_class)
    if not a or not b:
        return False
    forms = [{x[-1], " ".join(x), " ".join(x[-2:])} for x in (a, b)]
    return a[-1] == b[-1] or any(forms[0] & g and forms[1] & g for g in _SAME_NAME)


def one_if_detailed(command: str, ids: list[str], answer: str, classes: dict) -> list[str]:
    """The matched nodes, or only the answer when the request says more than the kind of object ("the gold
    vase", "the pot next to the flowers"): the model once listed all three of room_0's vases for "the gold
    vase", and the search then took the white one (2026-12-10). "The stool" keeps every stool."""
    words = set(re.findall(r"[a-z0-9]+", _VERB_RE.sub("", command.lower()))) - {"the", "a", "an", "any", "some", "my"}
    if answer not in ids and ids:       # missing objects only: the answer is a place to look for them
        answer = ids[0]
    plain = len(words) <= 1 or words <= set(classes[answer].lower().split())
    return ids if plain or len(ids) < 2 else [answer]


def other_names(command: str, classes: dict, gemini_client: GeminiClient) -> list[str]:
    """The nodes whose class may be the detector's wrong word for the requested object, likeliest word first
    ([] when none). Its own question, about names only: with the room's layout in front of it the model sent the
    robot to "a likely place" for room_0's basket, which the memory calls a handbag, in 10 of 10 requests, and the
    search then refused the basket as a handbag from 1 m away (tests U3_basket, M4_basket, 2026-12-10)."""
    words = sorted({c.lower() for c in classes.values()})
    query = _VERB_RE.sub("", command.splitlines()[0]).strip() or command
    answer = gemini_client.generate(NAMES_PROMPT, f"Asked for: {query}\nWords in this room: {', '.join(words)}", temperature=0.0)
    m = re.search(r"NAMES:\s*(.*)", answer)
    names = [w.strip(" .\"'`[]").lower() for w in m.group(1).split(",")] if m else []
    return [k for w in names if w in words for k in sorted(classes) if classes[k].lower() == w]


def looks_like(command: str, ids: list[str], node_embeddings: dict, embedder, vocab: list[str], top: int = 20) -> list[str]:
    """Of ids, the nodes whose stored appearance has the request among its top words of the vocabulary. The second
    check on other_names(), which names something for nearly every request. In room_0 (246 words, 2026-12-10) the
    basket's node (a "handbag") has "basket" 11th, but "umbrella" 36th and "laptop" 133rd; the filing cabinet has
    "microwave" 94th. One room, so top is a first value."""
    query = _VERB_RE.sub("", command.splitlines()[0]).strip() or command
    query = re.sub(r"^(the|a|an|my|some|any)\s+", "", query.lower())
    text = np.asarray(embedder.embed_text([query] + [w for w in vocab if w != query]), dtype=np.float32)
    kept = []
    for k in ids:
        if node_embeddings.get(k) is None:
            continue
        s = text @ np.asarray(node_embeddings[k], dtype=np.float32) / np.linalg.norm(text, axis=1)
        rank = int((s[1:] > s[0]).sum()) + 1
        logger.info(f"{k}: {query!r} is word {rank} of {len(s)} for its appearance")
        if rank <= top:
            kept.append(k)
    return kept


def rank_by_look(command: str, node_embeddings: dict, embedder_factory, classes: dict, most: int = 10) -> str:
    """The nodes whose stored appearance is nearest the request's words, as prompt text ("" without embeddings).
    Given with every request rather than as a tool: the model skipped the tool and took the first of room_0's
    three vases, and the call itself failed in google-genai (2026-12-10)."""
    ids = [k for k, e in node_embeddings.items() if e is not None and k in classes]
    if not ids:
        return ""
    query = _VERB_RE.sub("", command.splitlines()[0]).strip() or command
    scores = make_yoloe_similarity_tool(node_embeddings, embedder_factory)(ids, query)["scores"]
    return (f'LOOKS LIKE THE REQUEST ("{query}"):\n'
            + "\n".join(f"  {k} ({classes[k]}): {s:.3f}" for k, s in list(scores.items())[:most]))


def colour_text(command: str, data: dict, ids) -> str:
    """For a request that names a colour: each object's place and the median colour of its voxels, as prompt text
    ("" for any other request, whose prompt stays as it was). The appearance scores hardly tell colours apart:
    for "the white pot on the floor" room_0's gold vase scored best, and the model took it although the JSON had
    the place right (2026-12-10)."""
    if not _COLOUR_RE.search(command.splitlines()[0]) or data.get("voxel_map") is None:
        return ""
    nodes, lines = data["scene_graph"].object_nodes, []
    for k, (h, s, v) in node_colours(data).items():
        if k not in ids or k not in nodes:
            continue
        n = nodes[k]
        place = f"{n.parent_relation or 'at'} {n.parent.node_id}" if n.parent is not None else "place unknown"
        lines.append(f"  {k} ({n.node_class}), {place}: hue {h:.0f}, saturation {s:.2f}, brightness {v:.2f}")
    for r in data.get("missing_objects") or []:
        if r["colour"] is not None:
            h, s, v = r["colour"]
            lines.append(f"  {r['id']} ({r['class']}), MISSING, may be at any place: hue {h:.0f}, saturation {s:.2f}, "
                         f"brightness {v:.2f}")
    keep = " Keep every MISSING one: it may be there now." if data.get("missing_objects") else ""
    return COLOUR_NOTE.format(keep=keep) + "\n".join(lines) if lines else ""


def missing_text(data: dict) -> str:
    """The memory's missing objects as prompt text, "" when it has none."""
    lines = []
    for r in data.get("missing_objects") or []:
        was = [f"was {r['relation'] or 'at'} {r['support']}"] if r["support"] else []
        was += [f"was next to {n}" for n in r["next_to"]]
        lines.append(f"  {r['id']} ({r['class']}): {', '.join(was) or 'old place unknown'}")
    return MISSING_NOTE.format(lines="\n".join(lines)) if lines else ""


def ground(room_json: dict, command: str, gemini_client: GeminiClient, valid_ids, looks: str = "",
           temperature: float | None = None, allowed: dict | None = None,
           room_text: str | None = None) -> tuple[str, str, str]:
    """Asks Gemini which object or receptacle of `room_json` the command
    targets. Returns (thought, id, raw response); raises ValueError on an
    unparseable answer or an id not in `valid_ids`."""
    user_prompt = USER_TEMPLATE.format(user_request=command,
                                       room_json=room_text if room_text is not None else json.dumps(room_json, indent=2))
    if looks:
        user_prompt += "\n" + looks
    if allowed:     # the ids the robot can still go to: the model named searched ones and floor_0 otherwise
        user_prompt += ("\nThe target was NOT found at the places already searched: treat it as missing (rule 3). "
                        "Answer with exactly one of these ids (id: class), the most likely place left:\n"
                        + ", ".join(f"{k}: {c}" for k, c in sorted(allowed.items())))
    response = gemini_client.generate(SYSTEM_PROMPT, user_prompt, temperature=temperature)
    thought, target_id = parse_response(response, valid_ids)
    return thought, target_id, response


def plan(
    scene_graph_path: Path,
    command: str,
    gemini_client: GeminiClient,
    semantic_decoding_cfg: dict | None = None,
    with_relations: bool = True,
    searched: tuple[str, ...] = (),
    hypotheses: bool = False,
    compact_relevant: int | None = None,
    hypothesis_kinds: tuple[str, ...] = ("appeared",),
    hypotheses_first: bool = True,
    belief: bool = False,
    robot_xy: tuple[float, float] | None = None,
    region_scores: dict[str, float] | None = None,
) -> TaskPlan:
    """semantic_decoding_cfg: the pipeline config's `semantic_decoding:`
    section -- its YOLOE text model ranks the objects by how much they look
    like the request (rank_by_look()). Pass None to plan from the names alone.
    The ranking is also off for a graph whose node embeddings are not YOLOE's
    (built with semantic_decoding.embedding "clip"): rebuild it to get it back.
    with_relations=False gives Gemini the names-only room JSON (the baseline).
    searched: ids the robot already visited without finding the target
    (task_planning/object_search.py). They are marked in the room JSON and
    are not accepted as the answer.
    hypotheses: also list the scene's recognition-free hypotheses
    (<scene>_hypotheses.json, task_planning/hypothesis_memory.py) as
    navigable "unknown object" entries (prompt rule 8), only hypothesis_kinds:
    by default what appeared since the last visit. All anonymous objects
    (~180 in an Infinigen living room) would make the room JSON ~14x longer;
    they are for the search ranking (hypothesis_memory.rank_candidates).
    hypotheses_first: when the memory holds no place for the target under its own
    name (never named, only guessed at as another class, or known to be missing), go
    to the hypotheses left before any guess: the best by size, P and distance from
    robot_xy (hypothesis_memory.rank_candidates). The LLM put them 3rd to 5th, and two of four searches
    that listed one ran out of time or places first (H3 layouts 0-1, 2026-12-17).
    region_scores: how much each appeared region's pictures look like the target (task_planning/region_pictures.py);
    the one that does goes first.
    belief: the detection-only baseline B3 (task_planning/belief_search.py): when
    the memory holds no place for the target, the next place comes from
    CMAR-search's score over likelihood and distance from robot_xy (map frame).
    compact_relevant: send the compact prompt (hypothesis_memory.compact_prompt)
    with only this many objects, the best by YOLOE similarity to the command
    (all objects when the graph has no YOLOE embeddings), instead of the
    indented room JSON.
    """
    data = load_scene_graph(scene_graph_path)
    scene_graph = data["scene_graph"]
    node_centroids = data.get("node_centroids", {})
    node_embeddings = data.get("node_embeddings", {})

    room_json = build_room_json(scene_graph, with_relations=with_relations)
    hyp_nodes = {}
    if hypotheses:
        from task_planning import hypothesis_memory as HM
        hyp_nodes = HM.as_nodes(HM.load_hypotheses(scene_graph_path, kinds=hypothesis_kinds))
        room_json = HM.add_to_room_json(room_json, hyp_nodes, scene_graph.root.node_id)
        node_centroids = {**node_centroids, **{k: n["centroid"] for k, n in hyp_nodes.items()}}
    if searched:
        room_json = mark_searched(room_json, searched)
    # a node the robot cannot walk to (no stored centroid, e.g. floor_0) is no answer either
    valid_ids = {k for k in scene_graph.object_nodes if k not in set(searched) and node_centroids.get(k) is not None}
    valid_ids |= {k for k in hyp_nodes if k not in set(searched)}
    if searched:    # looking for a missing object: walls, windows, doors are no place to search
        structural = {"wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door", "picture", "projector",
                      "light switch", "light bulb", "bulletin board", "mirror", "painting"}
        valid_ids = {k for k in valid_ids if k in hyp_nodes
                     or scene_graph.object_nodes[k].node_class.lower() not in structural} or valid_ids
    if not valid_ids:
        raise ValueError("Every node of the scene graph was searched; nothing left to try.")

    look_ok = semantic_decoding_cfg is not None and data.get("embedding_space") == "yoloe"
    if semantic_decoding_cfg is not None and not look_ok:
        logger.warning(f"{Path(scene_graph_path).name}: node embeddings are {data.get('embedding_space')!r}, not YOLOE's; "
                       "no appearance ranking (rebuild the graph with semantic_decoding.embedding 'yoloe')")
    embedder: list = []

    def _build_text_embedder():
        # the query goes through YOLOE's text tower: the space the graph's YOLOE node embeddings are in
        if not embedder:
            from semantic_decoding.yoloe_embedder import YOLOEEmbedder
            embedder.append(YOLOEEmbedder.from_config(semantic_decoding_cfg))
        return embedder[0]

    # a request with a colour gets the measured colours INSTEAD of the appearance scores: with both, the model
    # chose the white pot by place and colour and then went back to the gold vase for its score (1 of 10 answers)
    looks = colour_text(command, data, valid_ids)
    missing = {r["id"]: r for r in data.get("missing_objects") or []}
    classes = {k: n.node_class for k, n in scene_graph.object_nodes.items()} | {k: r["class"] for k, r in missing.items()} \
        | {k: n["class"] for k, n in hyp_nodes.items()}
    node_embeddings = node_embeddings | {k: r["embedding"] for k, r in missing.items()}
    if not looks and look_ok:
        looks = rank_by_look(command, {k: e for k, e in node_embeddings.items() if k in valid_ids or k in missing},
                             _build_text_embedder, classes)
    looks = "\n".join(t for t in (looks, missing_text(data)) if t)

    room_text = None
    if compact_relevant is not None:
        from task_planning import hypothesis_memory as HM
        relevant = None
        if look_ok and data.get("node_embeddings"):
            sim = make_yoloe_similarity_tool(data["node_embeddings"], _build_text_embedder)
            relevant = HM.relevant_ids(sim(list(data["node_embeddings"]), command)["scores"], k=compact_relevant)
        changes = HM.load_hypotheses(scene_graph_path, kinds=("vanished", "appeared")) if hypotheses else []
        room_text = HM.compact_prompt(room_json, relevant, changes)

    # the model tends to name the target's old receptacle again after it was searched, or the floor:
    # one retry that says so, rather than failing the whole plan
    asked = command
    for attempt in (1, 2):
        try:
            thought, receptacle_id, response = ground(
                room_json, asked, gemini_client, valid_ids, looks=looks, temperature=0.0,
                allowed={k: (scene_graph.object_nodes[k].node_class if k in scene_graph.object_nodes
                             else "unknown object") for k in valid_ids} if searched else None,
                room_text=room_text)
            break
        except ValueError as e:
            bad = re.search(r"receptacle_id '([^']+)'", str(e))
            if attempt == 2 or not bad:
                raise
            why = ("was already searched" if bad.group(1) in set(searched) else
                   "is missing, so it belongs in MATCHES, not in CALL" if bad.group(1) in missing else
                   "is not a place the robot can go to")
            logger.warning(f"{bad.group(1)!r} {why}; asking again")
            asked = (f"{command}\n(Do not answer {bad.group(1)}: it {why}. Answer the id of another receptacle "
                     f"that is not marked searched.)")

    target_ids = one_if_detailed(command, parse_matches(response, valid_ids, receptacle_id, missing), receptacle_id, classes)
    target_ids = [k for k in target_ids if k not in hyp_nodes]      # a place to look, not known to be the target
    if not target_ids and not searched:     # nothing has that name: perhaps under another word
        target_ids = other_names(command, {k: classes[k] for k in [*valid_ids, *missing] if k not in hyp_nodes}, gemini_client)
        if target_ids and look_ok:
            vocab = [w.strip().lower() for w in VOCAB_FILE.read_text().splitlines() if w.strip() and w[0] != "#"]
            target_ids = looks_like(command, target_ids, node_embeddings, _build_text_embedder(), sorted(set(vocab)))
        if target_ids:
            first = target_ids[0]
            target_ids = [k for k in target_ids if classes[k] == classes[first]]
            receptacle_id = next((k for k in target_ids if k not in missing), receptacle_id)   # else the likely place
            thought += f" [nothing is called that; {first} may be it under another name]"
            logger.info(f"no object has the requested name; taking {', '.join(target_ids)} for it")

    known = any(k in scene_graph.object_nodes for k in target_ids)
    if belief and not known:
        from task_planning import belief_search
        structural = {"wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door"}
        places = {k: {"class": classes[k], "centroid": node_centroids[k]} for k in valid_ids - set(hyp_nodes)
                  if classes[k].lower() not in structural}
        if places:
            wanted = re.sub(r"^(the|a|an|my|some|any)\s+", "", _VERB_RE.sub("", command.splitlines()[0]).strip().lower())
            receptacle_id, scores = belief_search.next_place(wanted, places, gemini_client, robot_xy)
            thought += f" [belief search: {receptacle_id} scores {scores[receptacle_id]:.2f} of {len(scores)} places]"
    left = {k: n for k, n in hyp_nodes.items() if k in valid_ids}
    # a node of another class is a guess: "basket" became handbag_0 and vase_1, "ceramic jar" vase_0, and the search
    # went to those first and then refused the jar at its real place as unlike vase_0 (H3 layout h3bL0, 2026-12-23)
    wanted = wanted_name(command)
    named = [k for k in target_ids if is_called(wanted, classes[k])]
    known = any(k in scene_graph.object_nodes for k in named)
    if hypotheses_first and left and not known:
        first = HM.first_region(wanted, left, robot_xy, region_scores)
    if hypotheses_first and left and not known and receptacle_id != first:
        logger.info(f"the memory has no place for the target: {first} (P {left[first]['P']}) before {receptacle_id}")
        thought += f" [no known place for it; {first} appeared since the last visit, so look there first]"
        receptacle_id = first

    centroid = node_centroids.get(receptacle_id)
    if centroid is None:
        logger.warning(
            f"No centroid stored for {receptacle_id!r} (scene graph saved before centroid "
            "persistence, or this node has no matching fused instance) -- navigation_target will be null."
        )

    return TaskPlan(
        command=command,
        room=Path(scene_graph_path).stem,
        receptacle_id=receptacle_id,
        receptacle_class=(scene_graph.object_nodes[receptacle_id].node_class if receptacle_id in scene_graph.object_nodes
                          else hyp_nodes[receptacle_id]["class"]),
        navigation_target=centroid,
        thought=thought,
        raw_response=response,
        target_ids=target_ids,
        target_guessed=not named,
        regions={k: [float(v) for v in n["centroid"]] for k, n in left.items()} if not known else {},
    )
