"""Orchestrates a single task-planning query: load a saved scene graph, ask
Gemini which receptacle a human command targets, and resolve that into a
concrete navigation point using the centroids persisted by
scene_graph/storage/serializer.py.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from scene_graph.storage.serializer import load_scene_graph
from task_planning.yoloe_similarity_tool import make_yoloe_similarity_tool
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
_THOUGHT_RE = re.compile(r'THOUGHT:\s*(.*?)(?:\nCALL:|\Z)', re.DOTALL)


@dataclass
class TaskPlan:
    command: str
    room: str
    receptacle_id: str
    receptacle_class: str
    navigation_target: list[float] | None
    thought: str
    raw_response: str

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


def ground(room_json: dict, command: str, gemini_client: GeminiClient, valid_ids, tools=None,
           temperature: float | None = None, allowed: dict | None = None,
           room_text: str | None = None) -> tuple[str, str, str]:
    """Asks Gemini which object or receptacle of `room_json` the command
    targets. Returns (thought, id, raw response); raises ValueError on an
    unparseable answer or an id not in `valid_ids`."""
    user_prompt = USER_TEMPLATE.format(user_request=command,
                                       room_json=room_text if room_text is not None else json.dumps(room_json, indent=2))
    if not tools:   # else the model may answer with a get_yoloe_similarity call it cannot make
        user_prompt += "\n(get_yoloe_similarity is not available here: decide from the JSON alone.)"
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
    hypotheses: bool = False,
    compact_relevant: int | None = None,
    hypothesis_kinds: tuple[str, ...] = ("appeared",),
) -> TaskPlan:
    """semantic_decoding_cfg: the pipeline config's `semantic_decoding:`
    section -- only used to lazily load YOLOE's text model
    (yoloe_text_weights) if Gemini actually calls the get_yoloe_similarity
    tool (task_planning/yoloe_similarity_tool.py); a query that never needs
    visual disambiguation never loads it. Pass None to disable the tool. The
    tool is also off for a graph whose node embeddings are not YOLOE's (built
    with semantic_decoding.embedding "clip"): rebuild it to get the tool back.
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
        structural = {"wall", "floor", "ceiling", "window", "curtain", "blind", "blinds", "door", "picture", "projector"}
        valid_ids = {k for k in valid_ids if k in hyp_nodes
                     or scene_graph.object_nodes[k].node_class.lower() not in structural} or valid_ids
    if not valid_ids:
        raise ValueError("Every node of the scene graph was searched; nothing left to try.")

    tools = None
    # a client that cannot make function calls (the local Ollama model) would write the call out as text and
    # never name a place: it gets no tool, and ground() tells it to decide from the JSON
    if semantic_decoding_cfg is not None and getattr(gemini_client, "supports_tools", True):
        space = data.get("embedding_space")
        if space == "yoloe":
            def _build_text_embedder():
                # the query goes through YOLOE's text tower: the space the graph's YOLOE node embeddings are in
                from semantic_decoding.yoloe_embedder import YOLOEEmbedder
                return YOLOEEmbedder.from_config(semantic_decoding_cfg)
            tools = [make_yoloe_similarity_tool(node_embeddings, _build_text_embedder)]
        else:
            logger.warning(f"{Path(scene_graph_path).name}: node embeddings are {space!r}, not YOLOE's; "
                           "get_yoloe_similarity is off (rebuild the graph with semantic_decoding.embedding 'yoloe')")

    room_text = None
    if compact_relevant is not None:
        from task_planning import hypothesis_memory as HM
        relevant = None
        if data.get("embedding_space") == "yoloe" and node_embeddings and semantic_decoding_cfg is not None:
            from semantic_decoding.yoloe_embedder import YOLOEEmbedder
            sim = make_yoloe_similarity_tool(node_embeddings, lambda: YOLOEEmbedder.from_config(semantic_decoding_cfg))
            relevant = HM.relevant_ids(sim(list(node_embeddings), command)["scores"], k=compact_relevant)
        changes = HM.load_hypotheses(scene_graph_path, kinds=("vanished", "appeared")) if hypotheses else []
        room_text = HM.compact_prompt(room_json, relevant, changes)

    # the model tends to name the target's old receptacle again after it was searched, or the floor:
    # one retry that says so, rather than failing the whole plan
    asked = command
    for attempt in (1, 2):
        try:
            thought, receptacle_id, response = ground(
                room_json, asked, gemini_client, valid_ids, tools=tools,
                allowed={k: (scene_graph.object_nodes[k].node_class if k in scene_graph.object_nodes
                             else "unknown object") for k in valid_ids} if searched else None,
                room_text=room_text)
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
        receptacle_class=(scene_graph.object_nodes[receptacle_id].node_class if receptacle_id in scene_graph.object_nodes
                          else hyp_nodes[receptacle_id]["class"]),
        navigation_target=centroid,
        thought=thought,
        raw_response=response,
    )
