"""Orchestrates a single task-planning query: load a saved scene graph, ask
Gemini which receptacle a human command targets, and resolve that into a
concrete navigation point using the centroids persisted by
scene_graph/storage/serializer.py.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scene_graph.storage.missing_objects import node_colours
from scene_graph.storage.serializer import load_scene_graph
from task_planning.clip_tool import make_clip_similarity_tool
from task_planning.gemini_client import GeminiClient
from task_planning.object_search import mark_searched
from task_planning.prompts import COLOUR_NOTE, MISSING_NOTE, NAMES_PROMPT, SYSTEM_PROMPT, USER_TEMPLATE
from task_planning.scene_memory import build_room_json

logger = logging.getLogger(__name__)
VOCAB_FILE = Path(__file__).resolve().parents[1] / "configs" / "vocab" / "indoor_objects.txt"
# Keep usable alias answers by prompt, question and model to make repeated comparisons easier.
# SGN_OTHER_NAMES_CACHE: another file; "off" asks every time.
OTHER_NAMES_CACHE = Path(__file__).resolve().parents[1] / "outputs" / "task_plans" / "other_names_cache.json"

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


def one_if_detailed(command: str, ids: list[str], answer: str, classes: dict) -> list[str]:
    """The matched nodes, or only the answer when the request says more than the kind of object ("the gold
    vase", "the pot next to the flowers"): the model once listed all three of room_0's vases for "the gold
    vase", and the search then took the white one (2026-12-10). "The stool" keeps every stool."""
    words = set(re.findall(r"[a-z0-9]+", _VERB_RE.sub("", command.lower()))) - {"the", "a", "an", "any", "some", "my"}
    if answer not in ids and ids:       # missing objects only: the answer is a place to look for them
        answer = ids[0]
    plain = len(words) <= 1 or words <= set(classes[answer].lower().split())
    return ids if plain or len(ids) < 2 else [answer]


def _usable_names(answer: object, words: list[str]) -> list[str]:
    match = re.search(r"NAMES:\s*(.*)", answer) if isinstance(answer, str) else None
    names = [word.strip(" .\"'`[]").lower() for word in match.group(1).split(",")] if match else []
    return [word for word in names if word != "none" and word in words]


def _read_other_names_cache(path: Path) -> dict:
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("Cannot read other-names cache %s: %s", path, exc)
        return {}
    if not isinstance(cache, dict):
        logger.warning("Ignoring other-names cache %s: expected a JSON object", path)
        return {}
    return cache


def _remember_other_names(path: Path, key: str, answer: str, words: list[str], names: list[str]) -> list[str]:
    """Save a usable answer while retaining entries written by concurrent planners."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a separate file because the cache itself is replaced atomically.
        with path.with_name(path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            known = _read_other_names_cache(path)
            existing = _usable_names(known.get(key), words)
            if existing:
                return existing
            known[key] = answer
            with TemporaryDirectory(dir=path.parent, prefix=".other-names-") as directory:
                staged = Path(directory) / path.name
                staged.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
                staged.replace(path)
    except OSError as exc:
        logger.warning("Cannot write other-names cache %s: %s", path, exc)
    return names


def other_names(command: str, classes: dict, gemini_client: GeminiClient) -> list[str]:
    """The nodes whose class may be the detector's wrong word for the requested object, likeliest word first
    ([] when none). Its own question, about names only: with the room's layout in front of it the model sent the
    robot to "a likely place" for room_0's basket, which the memory calls a handbag, in 10 of 10 requests, and the
    search then refused the basket as a handbag from 1 m away (tests U3_basket, M4_basket, 2026-12-10)."""
    words = sorted({c.lower() for c in classes.values()})
    query = _VERB_RE.sub("", command.splitlines()[0]).strip() or command
    question = f"Asked for: {query}\nWords in this room: {', '.join(words)}"
    setting = os.environ.get("SGN_OTHER_NAMES_CACHE", "")
    if setting.lower() == "off":
        names = _usable_names(gemini_client.generate(NAMES_PROMPT, question, temperature=0.0), words)
    else:
        path = Path(setting) if setting else OTHER_NAMES_CACHE
        provider = type(gemini_client)
        request = (provider.__module__, provider.__qualname__, getattr(gemini_client, "model", None),
                   NAMES_PROMPT, question)
        key = hashlib.sha256(json.dumps(request).encode("utf-8")).hexdigest()
        names = _usable_names(_read_other_names_cache(path).get(key), words)
        if names:
            logger.info("other names: the answer stored in %s", path)
        else:
            answer = gemini_client.generate(NAMES_PROMPT, question, temperature=0.0)
            names = _usable_names(answer, words)
            if names:
                names = _remember_other_names(path, key, answer, words, names)
    return [k for w in names for k in sorted(classes) if classes[k].lower() == w]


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
    scores = make_clip_similarity_tool(node_embeddings, embedder_factory)(ids, query)["scores"]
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
           temperature: float | None = None, allowed: dict | None = None) -> tuple[str, str, str]:
    """Asks Gemini which object or receptacle of `room_json` the command
    targets. Returns (thought, id, raw response); raises ValueError on an
    unparseable answer or an id not in `valid_ids`."""
    user_prompt = USER_TEMPLATE.format(user_request=command, room_json=json.dumps(room_json, indent=2))
    if any("previous_place" in item for place in room_json.values() for item in place.get("contains", [])):
        user_prompt += ("\nUse previous_place only to identify a moved object from an older description. "
                        "Prefer current matches. Never use a previous location as the current destination.")
    if looks:
        user_prompt += "\n" + looks
    if allowed:     # the ids the robot can still go to: the model named searched ones and floor_0 otherwise
        user_prompt += ("\nThe target was NOT found at the places already searched: treat it as missing (rule 3). "
                        "Answer with exactly one of these ids (id: class), the most likely place left:\n"
                        + ", ".join(f"{k}: {c}" for k, c in sorted(allowed.items())))
    response = gemini_client.generate(SYSTEM_PROMPT, user_prompt, temperature=temperature)
    thought, target_id = parse_response(response, valid_ids)
    return thought, target_id, response


def previous_neighbour(command, graph, centres, valid_ids, answer):
    """Resolve a unique former neighbour when no current instance fits the spatial clue.

    Use the model's object class, including its aliases. Require a stationary,
    unambiguous landmark and either a recorded edge or nearby shared support.
    """
    match = re.search(r"\bnext to (?:the |a |an )?([\w -]+)[.?!]?$", command.strip().lower())
    history = getattr(graph, "place_history", {})
    if not match or not history or not getattr(graph, "place_history_enabled", False):
        return None
    nodes = graph.object_nodes
    label = match[1].strip()
    anchors = [k for k, n in nodes.items() if label in (n.node_class.lower(), n.node_class.lower() + "s")]
    if len(anchors) != 1 or anchors[0] in history:
        return None
    anchor = anchors[0]
    status = getattr(graph, "object_status", {}) or {}
    if centres.get(anchor) is None or status.get(anchor) == "stale":
        return None
    supports = {e["object"] for e in getattr(graph, "relations", []) or []
                if e["subject"] == anchor and e["predicate"] == "on" and e.get("status", "current") == "current"}
    parent = nodes[anchor].parent
    if parent:
        supports.add(parent.node_id)
    supports.discard(graph.root.node_id)
    neighbours = {e["b"] if e["a"] == anchor else e["a"] for e in getattr(graph, "next_to", []) or []
                  if anchor in (e["a"], e["b"])}
    for edge in getattr(graph, "relations", []) or []:
        if edge["predicate"] == "next to" and edge.get("status", "current") == "current":
            if anchor in (edge["subject"], edge["object"]):
                neighbours.update((edge["subject"], edge["object"]))

    # A conservative centroid radius for small objects on a common support.
    def close(point):
        return np.linalg.norm(np.subtract(point, centres[anchor])) <= 0.6

    candidates = []
    for k in valid_ids:
        if k == anchor or nodes[k].node_class != nodes[answer].node_class:
            continue
        if k in neighbours or close(centres[k]):
            return None
        if not history.get(k) or status.get(k) == "stale":
            continue
        event = history[k][-1]
        previous = event["previous"]
        if (any(edge.split(" (")[0] == f"next to {anchor}" for edge in previous.get("also", []))
                or (previous.get("support") in supports and close(event["from"]))):
            candidates.append(k)
    return candidates[0] if len(candidates) == 1 else None


def plan(
    scene_graph_path: Path,
    command: str,
    gemini_client: GeminiClient,
    semantic_decoding_cfg: dict | None = None,
    with_relations: bool = True,
    searched: tuple[str, ...] = (),
) -> TaskPlan:
    """semantic_decoding_cfg: the pipeline config's `semantic_decoding:`
    section -- its text model, in the graph's embedding space, ranks the
    objects by how much they look like the request (rank_by_look()). Pass
    None to plan from the names alone.
    with_relations=False gives Gemini the names-only room JSON (the baseline).
    searched: ids the robot already visited without finding the target
    (task_planning/object_search.py). They are marked in the room JSON and
    are not accepted as the answer.
    """
    data = load_scene_graph(scene_graph_path)
    scene_graph = data["scene_graph"]
    node_centroids = data.get("node_centroids", {})
    node_embeddings = data.get("node_embeddings", {})

    room_json = build_room_json(scene_graph, with_relations=with_relations)
    if searched:
        room_json = mark_searched(room_json, searched)
    # a node the robot cannot walk to (no stored centroid, e.g. floor_0) is no answer either
    valid_ids = {k for k in scene_graph.object_nodes if k not in set(searched) and node_centroids.get(k) is not None}
    if searched:    # looking for a missing object: walls, windows, doors are no place to search
        structural = {"wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door", "picture", "projector",
                      "light switch", "light bulb", "bulletin board", "mirror", "painting"}
        valid_ids = {k for k in valid_ids if scene_graph.object_nodes[k].node_class.lower() not in structural} or valid_ids
    if not valid_ids:
        raise ValueError("Every node of the scene graph was searched; nothing left to try.")

    def _build_text_embedder():
        # the query must be embedded in the space the graph's node embeddings are in (YOLOE's text tower for
        # a graph built with semantic_decoding.embedding "yoloe", CLIP's otherwise)
        from semantic_decoding.yoloe_embedder import text_embedder
        return text_embedder(semantic_decoding_cfg, data.get("embedding_space", "clip"))

    # a request with a colour gets the measured colours INSTEAD of the appearance scores: with both, the model
    # chose the white pot by place and colour and then went back to the gold vase for its score (1 of 10 answers)
    looks = colour_text(command, data, valid_ids)
    missing = {r["id"]: r for r in data.get("missing_objects") or []}
    classes = {k: n.node_class for k, n in scene_graph.object_nodes.items()} | {k: r["class"] for k, r in missing.items()}
    node_embeddings = node_embeddings | {k: r["embedding"] for k, r in missing.items()}
    if not looks and semantic_decoding_cfg is not None:
        looks = rank_by_look(command, {k: e for k, e in node_embeddings.items() if k in valid_ids or k in missing},
                             _build_text_embedder, classes)
    looks = "\n".join(t for t in (looks, missing_text(data)) if t)

    # the model tends to name the target's old receptacle again after it was searched, or the floor:
    # one retry that says so, rather than failing the whole plan
    asked = command
    for attempt in (1, 2):
        try:
            thought, receptacle_id, response = ground(
                room_json, asked, gemini_client, valid_ids, looks=looks, temperature=0.0,
                allowed={k: scene_graph.object_nodes[k].node_class for k in valid_ids} if searched else None)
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
    if not target_ids and not searched:     # nothing has that name: perhaps under another word
        target_ids = other_names(command, {k: classes[k] for k in [*valid_ids, *missing]}, gemini_client)
        if target_ids and semantic_decoding_cfg is not None:
            vocab = [w.strip().lower() for w in VOCAB_FILE.read_text().splitlines() if w.strip() and w[0] != "#"]
            target_ids = looks_like(command, target_ids, node_embeddings, _build_text_embedder(), sorted(set(vocab)))
        if target_ids:
            first = target_ids[0]
            target_ids = [k for k in target_ids if classes[k] == classes[first]]
            receptacle_id = next((k for k in target_ids if k not in missing), receptacle_id)   # else the likely place
            thought += f" [nothing is called that; {first} may be it under another name]"
            logger.info(f"no object has the requested name; taking {', '.join(target_ids)} for it")

    if with_relations and not searched and receptacle_id in target_ids:
        former = previous_neighbour(command, scene_graph, node_centroids, valid_ids, receptacle_id)
        if former and former != receptacle_id:
            logger.info("Previous neighbour resolves %s to %s at its current location", receptacle_id, former)
            thought += f" [unique previous neighbour: {former}, use current location]"
            receptacle_id, target_ids = former, [former]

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
        receptacle_class=scene_graph.object_nodes[receptacle_id].node_class,
        navigation_target=centroid,
        thought=thought,
        raw_response=response,
        target_ids=target_ids,
    )
