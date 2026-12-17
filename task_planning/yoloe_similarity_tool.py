"""A callable tool for the task-planning agent: given candidate object ids and a
text query, embeds the query with YOLOE's text tower and returns its cosine
similarity to each candidate's stored YOLOE embedding (the detector's own
512-d embedding, averaged over the object's views by fusion). Computed
locally: the embeddings are never sent to the LLM.

No extra vision model runs: the object side is the embedding the scene graph
already holds, and the query side is YOLOE's text tower, the space those
embeddings live in (semantic_decoding/yoloe_embedder.py).

google-genai's automatic function calling introspects a plain Python
callable's signature and docstring to build the tool schema the model sees
(GenerateContentConfig.tools accepts callables directly) -- both matter here,
not just for humans reading this file.

No `from __future__ import annotations` here: it turns the tool's annotations
into strings, and google-genai (1.42) checks each argument with
isinstance(value, annotation) before calling the tool, which raises on a
string -- every call then failed and Gemini only saw an error.
"""
import logging
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


def make_yoloe_similarity_tool(
    node_embeddings: dict[str, np.ndarray],
    text_embedder_factory: Callable[[], object],
) -> Callable[[list[str], str], dict]:
    """node_embeddings: {node_id: YOLOE embedding} from the loaded scene
    graph's pickle (scene_graph/storage/serializer.py). text_embedder_factory:
    a zero-arg callable returning an object with embed_text() in YOLOE's text
    space (semantic_decoding.yoloe_embedder.YOLOEEmbedder) -- called at most
    once, the first time the returned tool is invoked, so a query that never
    needs disambiguation never loads YOLOE's text model.
    """
    holder: dict[str, object] = {}

    def get_yoloe_similarity(candidate_ids: list[str], query: str) -> dict:
        """Returns cosine similarity between `query` and each candidate
        object's stored YOLOE visual embedding (how the object looked to the
        detector). Use this to pick between multiple objects of the same class
        when the request has a distinguishing visual detail (colour, material,
        size, etc.) that the class name alone can't resolve. candidate_ids
        must be ids already present in the room JSON. An id with no stored
        embedding gets a null score instead of an error.
        """
        if "embedder" not in holder:
            holder["embedder"] = text_embedder_factory()
        query_emb = np.asarray(holder["embedder"].embed_text([query])[0], dtype=np.float32)
        q_norm = np.linalg.norm(query_emb)

        scores: dict[str, float | None] = {}
        for cid in candidate_ids:
            emb = node_embeddings.get(cid)
            if emb is None:
                scores[cid] = None
                continue
            emb = np.asarray(emb, dtype=np.float32).ravel()
            scores[cid] = float(np.dot(query_emb, emb) / (q_norm * np.linalg.norm(emb) + 1e-8))

        ranked = dict(sorted(scores.items(), key=lambda kv: (kv[1] is None, -(kv[1] or 0.0))))
        logger.info(f"[tool] get_yoloe_similarity({candidate_ids!r}, {query!r}) -> {ranked}")
        return {"scores": ranked}

    return get_yoloe_similarity
