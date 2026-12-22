#!/usr/bin/env python3
"""Do relations help the robot pick the right object? Goal grounding on 3RScan.

For every object class that appears at least twice in a scan, a query is made
from a 3DSSG relation that only one of those objects has ("the pillow on the
bed", "the lamp attached to the wall", "the box next to the desk"). The target
is that object. Gemini (task_planning) answers each query twice, from the same
scene graph that prepare_3rscan.py built (voxel geometry, ground-truth objects):

  names       the room JSON with names only (the planner as it was)
  relations   the same JSON with relation types, side edges and status
  compact     H4 (docs/research_plan_unrecognised_changes.md, M5): task_planning.hypothesis_memory.compact_prompt
              with relations: every receptacle once with its item count, and only the --compact_k objects most
              like the query (YOLOE text-tower cosine of "a <class>" against the query; 3RScan's ground-truth
              objects have no image embedding), each with its relation, side relations and status
  compact_all the compact format with every object (separates the format from the selection)
--modes picks them (default: names relations).

Score 1 (CALL): the id the model answers with is the target. Score 2 (MATCHES, since 2026-12-22): the prompt asks for the
object itself on a line of its own, and CALL may be the furniture it is on; right when that line names the target alone. Chance = 1 / (objects of that class).
Results are split by whether our graph contains the relation the query uses,
which separates "relations help when we have them" from relation recall.

    python evaluation/grounding/ground_3rscan.py --root <relations_3dssg_extras dir> --dry_run   # queries only
    python evaluation/grounding/ground_3rscan.py --root <dir>                                     # needs GEMINI_API_KEY

Answers are cached in <out>/answers.jsonl, so a rerun continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from task_planning.scene_memory import room_json_from_edges  # noqa: E402

logger = logging.getLogger("grounding")

# 3DSSG predicate -> the phrase of the query (view-dependent and attribute predicates are left out)
PHRASE = {"standing on": "on", "lying on": "on", "supported by": "on",
          "inside": "in", "lying in": "in", "standing in": "in",
          "attached to": "attached to", "hanging on": "hanging on", "leaning against": "leaning against",
          "close by": "next to", "higher than": "above"}
# what our graph calls the same thing: query phrase -> (where, our predicate names)
OURS = {"on": ("tree", {"on"}), "in": ("tree", {"inside"}), "attached to": ("side", {"attached to"}),
        "hanging on": ("side", {"attached to"}), "leaning against": ("side", {"leaning against"}),
        "next to": ("side", {"next to"}), "above": ("side", {"above"})}
STRUCTURAL = {"wall", "floor", "ceiling"}
ROOT = "floor"


def scan_queries(meta: dict, max_per_scan: int, skip: int = 0, alternates: bool = False) -> list[dict]:
    """One query per object, from its first relation that fits only it; alternates: from its other such relations
    instead (each wording once), never the first."""
    labels = meta["objects"]
    by_label = defaultdict(list)
    for oid, lab in labels.items():
        if lab not in STRUCTURAL:
            by_label[lab].append(oid)
    has = defaultdict(set)                        # object -> {(phrase, anchor label)}
    for s, o, p in meta["gt"]:
        if p in PHRASE and s in labels and o in labels:
            has[s].add((PHRASE[p], labels[o]))
    queries = []
    for lab, ids in sorted(by_label.items()):
        if len(ids) < 2:
            continue
        for t in sorted(ids):
            used = []
            for s, o, p in meta["gt"]:
                if s != t or p not in PHRASE or o not in labels or labels[o] == lab:
                    continue
                key = (PHRASE[p], labels[o])
                if any(key in has[x] for x in ids if x != t):
                    continue          # another object of the class fits the same words
                if key in used:
                    continue
                used.append(key)
                if alternates and len(used) == 1:
                    continue
                queries.append({"scan": meta["scan"], "target": t, "label": lab, "phrase": key[0],
                                "anchor": o, "anchor_label": labels[o], "n_same": len(ids),
                                "query": f"the {lab} {key[0]} the {labels[o]}"})
                if not alternates:
                    break
    return queries[skip:skip + max_per_scan]


def scan_room(meta: dict, with_relations: bool) -> tuple[dict, set]:
    classes = {**meta["objects"], ROOT: "floor"}
    tree = [(c, p, r) for c, p, r in meta["voxel_tree"]]
    side = [(a, "next to", b) for a, b, _ in meta.get("voxel_next_to", [])]
    side += [(s, p, o) for s, p, o in meta.get("voxel_extra", [])]
    room = room_json_from_edges(ROOT, classes, tree, side, with_relations=with_relations)
    return room, set(classes)


def graph_has(meta: dict, q: dict) -> bool:
    """Does our graph hold the relation the query uses, between target and anchor?"""
    where, preds = OURS[q["phrase"]]
    t, a = q["target"], q["anchor"]
    anchor_floor = q["anchor_label"] == "floor"
    if where == "tree":
        return any(c == t and (p == a or (anchor_floor and p == ROOT)) and r in preds for c, p, r in meta["voxel_tree"])
    side = [(s, "next to", o) for s, o, _ in meta.get("voxel_next_to", [])] + [tuple(e) for e in meta.get("voxel_extra", [])]
    return any(p in preds and ((s == t and o == a) or (p == "next to" and s == a and o == t)) for s, p, o in side)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="prepare_3rscan.py output (scan dirs with meta.json)")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/grounding")
    ap.add_argument("--backend", choices=["gemini", "ollama"], default="gemini",
                    help="ollama: a local model (task_planning/ollama_client.py), no quota")
    ap.add_argument("--model", default=None, help="default: gemini-2.5-flash / qwen2.5:7b-instruct")
    ap.add_argument("--max_per_scan", type=int, default=6)
    ap.add_argument("--skip_per_scan", type=int, default=0,
                    help="held-out queries: leave out each scan's first N. The compact format was written after seeing "
                         "answers on the first 6 of each scan, so --skip_per_scan 6 gives queries it never saw")
    ap.add_argument("--alternates", action="store_true",
                    help="new queries on the same scans: each object's other relations, not the one of the first set")
    ap.add_argument("--limit", type=int, default=0, help="at most this many queries (0: all)")
    ap.add_argument("--sleep", type=float, default=7.0, help="seconds between API calls (free tier: ~10 a minute)")
    ap.add_argument("--retries", type=int, default=6, help="retries of a rate-limited or unavailable call")
    ap.add_argument("--dry_run", action="store_true", help="make the queries and the coverage numbers only")
    ap.add_argument("--modes", nargs="+", default=["names", "relations"],
                    choices=["names", "relations", "compact", "compact_all"])
    ap.add_argument("--compact_k", type=int, default=10, help="objects the compact prompt keeps")
    ap.add_argument("--text_weights", default="/home/ravindu/SceneGraphNav/external/Scene-Graph-Generation/yoloe-26x-seg.pt",
                    help="YOLOE text-prompt weights for the compact prompt's relevance")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    out = args.out or args.root / "grounding"
    out.mkdir(parents=True, exist_ok=True)

    metas = {m.parent.name: json.loads(m.read_text()) for m in sorted(args.root.glob("*/meta.json"))}
    queries = [q for meta in metas.values() for q in scan_queries(meta, args.max_per_scan, args.skip_per_scan, args.alternates)]
    if args.limit:
        queries = queries[:args.limit]
    for q in queries:
        q["graph_has"] = graph_has(metas[q["scan"]], q)
    (out / "queries.json").write_text(json.dumps(queries, indent=1))
    logger.info(f"{len(queries)} queries from {len(metas)} scans; our graph holds the queried relation for "
                f"{sum(q['graph_has'] for q in queries)}; phrases {dict(Counter(q['phrase'] for q in queries))}")
    if args.dry_run:
        return

    from task_planning.planner import ground

    if args.backend == "ollama":
        from task_planning.ollama_client import OllamaClient
        client = OllamaClient(model=args.model or "qwen2.5:7b-instruct")
        args.sleep = 0.0
    else:
        from task_planning.gemini_client import GeminiClient
        client = GeminiClient("", model=args.model or "gemini-2.5-flash")
    if client.is_stub:
        sys.exit("No model: no Gemini API key ($GEMINI_API_KEY or code/.env), or no Ollama server running.")
    relevance = _relevance(args.text_weights) if "compact" in args.modes else None
    cache_path = out / "answers.jsonl"
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            if not str(r.get("thought", "")).startswith("error: 4") and "UNAVAILABLE" not in str(r.get("thought")):
                done[(r["scan"], r["query"], r["mode"])] = r       # API errors of older runs are asked again
    with cache_path.open("a") as cache:
        for n, q in enumerate(queries):
            for mode in args.modes:
                key = (q["scan"], q["query"], mode)
                if key in done:
                    continue
                room, valid = scan_room(metas[q["scan"]], with_relations=mode != "names")
                text = prompt_text(room, q, mode, relevance, args.compact_k)
                thought, picked, named = None, None, None
                for attempt in range(args.retries + 1):
                    try:
                        thought, picked, answer = ground(room, q["query"], client, valid, temperature=0.0, room_text=text)
                        named = named_objects(answer, valid)
                        break
                    except ValueError as e:          # unparseable or invented id: a wrong answer
                        thought = f"error: {e}"
                        break
                    except Exception as e:           # the API: rate limit, overload; not an answer
                        if not _transient(e) or attempt == args.retries:
                            cache.close()
                            sys.exit(f"API error, stopping (answers so far are kept; rerun to continue): {e}")
                        wait = min(60 * 2 ** attempt, 600)
                        logger.warning(f"API busy ({str(e)[:60]}); retrying in {wait} s")
                        time.sleep(wait)
                r = {**q, "mode": mode, "picked": picked, "correct": picked == q["target"], "thought": thought,
                     "named": named, "correct_named": named == [q["target"]],
                     "prompt_tokens": _tokens(room, text)}
                done[key] = r
                cache.write(json.dumps(r) + "\n")
                cache.flush()
                if args.sleep:
                    time.sleep(args.sleep)
            if (n + 1) % 20 == 0:
                logger.info(f"{n + 1}/{len(queries)} queries answered")

    rows = [done[(q["scan"], q["query"], m)] for q in queries for m in args.modes
            if (q["scan"], q["query"], m) in done]
    report = make_report(queries, rows, getattr(client, "model", "?"), args.modes)
    (out / "report.md").write_text(report)
    print(report)


def named_objects(answer: str, valid) -> list[str]:
    """The ids on the answer's MATCHES line, as written (parse_matches() drops them when CALL is not among them)."""
    from task_planning.planner import _MATCHES_RE
    m = _MATCHES_RE.search(answer)
    ids = [i.strip(" []\"'`.") for i in m.group(1).split(",")] if m else []
    return list(dict.fromkeys(i for i in ids if i in set(valid)))


def _relevance(text_weights: str):
    """(query, [classes]) -> cosines, from YOLOE's text tower; embeddings cached by text."""
    import numpy as np
    from semantic_decoding.yoloe_embedder import YOLOETextModel
    model, cache = YOLOETextModel(text_weights), {}

    def emb(texts):
        new = [t for t in dict.fromkeys(texts) if t not in cache]
        if new:
            cache.update(zip(new, model(new)))
        return np.stack([cache[t] for t in texts])

    return lambda query, classes: (emb([f"a {c}" for c in classes]) @ emb([query])[0]).tolist()


def prompt_text(room: dict, q: dict, mode: str, relevance, k: int) -> str | None:
    """The room as the model reads it in this mode (None: the indented room JSON, as the planner sends it)."""
    from task_planning import hypothesis_memory as HM
    if mode in ("names", "relations"):
        return None
    if mode == "compact_all":
        return HM.compact_prompt(room, None, max_objects=10 ** 6)
    objs = [(e["id"], e["class"]) for v in room.values() for e in v.get("contains", [])]
    sims = relevance(q["query"], [c for _, c in objs])
    rel = HM.relevant_ids({i: s for (i, _), s in zip(objs, sims)}, k=k)
    return HM.compact_prompt(room, rel, max_objects=k)


def _tokens(room: dict, text: str | None) -> int:
    from task_planning import hypothesis_memory as HM
    return HM.token_estimate(text if text is not None else json.dumps(room, indent=2))


def _transient(e: Exception) -> bool:
    text = str(e)
    return any(k in text for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL", "timed out"))


def make_report(queries: list[dict], rows: list[dict], model: str, modes=("names", "relations")) -> str:
    text = _report(queries, rows, model, modes)
    if all("correct_named" in x for x in rows):
        text += "\n\n# The same answers, scored by the MATCHES line (the object itself)\n\n" + _report(
            queries, [{**x, "correct": x["correct_named"]} for x in rows], model, modes).split("\n", 2)[2]
    return text


def _report(queries: list[dict], rows: list[dict], model: str, modes=("names", "relations")) -> str:
    names = {"names": "Names only", "relations": "Names + relations", "compact": "Compact (top-k)",
             "compact_all": "Compact, all objects"}

    def acc(sel, mode):
        r = [x for x in rows if x["mode"] == mode and sel(x)]
        return f"{100 * sum(x['correct'] for x in r) / len(r):.0f}% ({sum(x['correct'] for x in r)}/{len(r)})" if r else "-"

    def chance(sel):
        qs = [q for q in queries if sel(q)]
        return f"{100 * sum(1 / q['n_same'] for q in qs) / len(qs):.0f}%" if qs else "-"

    lines = [f"# Goal grounding on 3RScan: {', '.join(names[m] for m in modes)}", "",
             f"{len(queries)} queries, each naming one of at least two objects of its class by a 3DSSG relation "
             "only it has. Same scene graphs (voxel geometry on ground-truth objects), same system prompt, "
             f"{model} at temperature 0.", "",
             "| Queries | n | Chance | " + " | ".join(names[m] for m in modes) + " |",
             "|---|---:|---:|" + "---:|" * len(modes)]
    groups = [("all", lambda x: True),
              ("our graph has the relation", lambda x: x["graph_has"]),
              ("our graph lacks it", lambda x: not x["graph_has"])]
    groups += [(f"phrase '{p}'", (lambda p: lambda x: x["phrase"] == p)(p))
               for p, _ in Counter(q["phrase"] for q in queries).most_common()]
    for name, sel in groups:
        n = sum(1 for q in queries if sel(q))
        lines.append(f"| {name} | {n} | {chance(sel)} | " + " | ".join(acc(sel, m) for m in modes) + " |")
    tok = {m: [x["prompt_tokens"] for x in rows if x["mode"] == m and x.get("prompt_tokens")] for m in modes}
    if any(tok.values()):
        lines += ["", "| Mode | median room tokens | mean |", "|---|---:|---:|"]
        lines += [f"| {names[m]} | {sorted(v)[len(v) // 2]} | {sum(v) / len(v):.0f} |" for m, v in tok.items() if v]
    pairs = [(a, b) for a, b in (("names", "relations"), ("relations", "compact"), ("relations", "compact_all"))
             if a in modes and b in modes]
    for a, b in pairs:
        by = {(x["scan"], x["query"], x["mode"]): x["correct"] for x in rows}
        both = [(by[(q["scan"], q["query"], a)], by[(q["scan"], q["query"], b)]) for q in queries
                if (q["scan"], q["query"], a) in by and (q["scan"], q["query"], b) in by]
        only_a, only_b = sum(x and not y for x, y in both), sum(y and not x for x, y in both)
        lines += ["", f"{names[a]} vs {names[b]} on the same {len(both)} queries: right only with {names[a]} "
                  f"{only_a}, only with {names[b]} {only_b}; exact McNemar p = {_mcnemar(only_a, only_b):.3f}."]
    return "\n".join(lines) + "\n"


def _mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial) p-value on the discordant pairs."""
    from math import comb
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


if __name__ == "__main__":
    main()
