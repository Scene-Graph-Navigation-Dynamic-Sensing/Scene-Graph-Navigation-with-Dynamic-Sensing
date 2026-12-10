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

from scene_graph.storage.serializer import load_scene_graph
from task_planning.clip_tool import make_clip_similarity_tool
from task_planning.gemini_client import GeminiClient
from task_planning.object_search import mark_searched
from task_planning.prompts import SYSTEM_PROMPT, USER_TEMPLATE
from task_planning.scene_memory import build_room_json

logger = logging.getLogger(__name__)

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


def parse_matches(response: str, node_ids, answer: str) -> list[str]:
    """The nodes the model says are the requested object itself, not a place it may be at. Empty when it names
    none, when the line is missing, or when its own answer is not among them (then the two lines disagree and
    the answer may be only a place)."""
    m = _MATCHES_RE.search(response)
    ids = [i for i in re.findall(r"[^,\[\]\"'`]+", m.group(1)) if i.strip()] if m else []
    ids = [i.strip() for i in ids if i.strip() in set(node_ids)]
    return list(dict.fromkeys(ids)) if answer in ids else []


def ground(room_json: dict, command: str, gemini_client: GeminiClient, valid_ids, tools=None,
           temperature: float | None = None, allowed: dict | None = None) -> tuple[str, str, str]:
    """Asks Gemini which object or receptacle of `room_json` the command
    targets. Returns (thought, id, raw response); raises ValueError on an
    unparseable answer or an id not in `valid_ids`."""
    user_prompt = USER_TEMPLATE.format(user_request=command, room_json=json.dumps(room_json, indent=2))
    if not tools:   # else the model may answer with a get_clip_similarity call it cannot make
        user_prompt += "\n(get_clip_similarity is not available here: decide from the JSON alone.)"
    if allowed:     # the ids the robot can still go to: the model named searched ones and floor_0 otherwise
        user_prompt += ("\nThe target was NOT found at the places already searched: treat it as missing (rule 3). "
                        "Answer with exactly one of these ids (id: class), the most likely place left:\n"
                        + ", ".join(f"{k}: {c}" for k, c in sorted(allowed.items())))
    response = gemini_client.generate(SYSTEM_PROMPT, user_prompt, tools=tools, temperature=temperature)
    thought, target_id = parse_response(response, valid_ids)
    return thought, target_id, response


def plan(
    scene_graph_path: Path,
    command: str,
    gemini_client: GeminiClient,
    semantic_decoding_cfg: dict | None = None,
    with_relations: bool = True,
    searched: tuple[str, ...] = (),
) -> TaskPlan:
    """semantic_decoding_cfg: the pipeline config's `semantic_decoding:`
    section (same NOVIC checkpoint used elsewhere) -- only used to lazily
    build a NOVICDecoder if Gemini actually calls the get_clip_similarity
    tool (see task_planning/clip_tool.py); a query that never needs visual
    disambiguation never loads it. Pass None to disable the tool entirely.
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

    tools = None
    if semantic_decoding_cfg is not None:
        space = data.get("embedding_space", "clip")

        def _build_text_embedder():
            # the query must be embedded in the space the graph's node embeddings are in (YOLOE's text tower for
            # a graph built with semantic_decoding.embedding "yoloe", CLIP's otherwise)
            from semantic_decoding.yoloe_embedder import text_embedder
            return text_embedder(semantic_decoding_cfg, space)
        tools = [make_clip_similarity_tool(node_embeddings, _build_text_embedder)]

    # the model tends to name the target's old receptacle again after it was searched, or the floor:
    # one retry that says so, rather than failing the whole plan
    asked = command
    for attempt in (1, 2):
        try:
            thought, receptacle_id, response = ground(
                room_json, asked, gemini_client, valid_ids, tools=tools,
                allowed={k: scene_graph.object_nodes[k].node_class for k in valid_ids} if searched else None)
            break
        except ValueError as e:
            bad = re.search(r"receptacle_id '([^']+)'", str(e))
            if attempt == 2 or not bad:
                raise
            why = "was already searched" if bad.group(1) in set(searched) else "is not a place the robot can go to"
            logger.warning(f"{bad.group(1)!r} {why}; asking again")
            asked = (f"{command}\n(Do not answer {bad.group(1)}: it {why}. Answer the id of another receptacle "
                     f"that is not marked searched.)")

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
        target_ids=parse_matches(response, valid_ids, receptacle_id),
    )
