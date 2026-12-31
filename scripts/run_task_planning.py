#!/usr/bin/env python3
"""
run_task_planning.py — Ground a human command against a saved scene graph
===========================================================================
Loads one already-built scene graph (outputs/scene_graphs/<scene>.pkl) and a
natural-language command, asks Gemini which receptacle the command targets
(task_planning/prompts.py), and prints/saves a navigation target resolved
from the centroids scene_graph/storage/serializer.py persists at save time.

"Room" here is just the scene graph's own name -- this pipeline has no
multi-room concept, so picking which scene graph to query is on the caller,
not this script (see task_planning/planner.py's module docstring / the
approved plan for the full rationale).

Usage:
    # --command given up front:
    python scripts/run_task_planning.py \\
        --scene_graph outputs/scene_graphs/synth_test.pkl \\
        --command "bring me the red mug"

    # --command omitted: prompts for it interactively
    python scripts/run_task_planning.py --scene_graph outputs/scene_graphs/synth_test.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import logging
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from object_fusion._dovsg_import import ensure_dovsg_importable
from task_planning.gemini_client import GeminiClient
from task_planning.ollama_client import OllamaClient
from task_planning.planner import plan

logger = logging.getLogger("run_task_planning")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene_graph", required=True, help="Path to a saved outputs/scene_graphs/<scene>.pkl")
    p.add_argument("--command", default=None,
                   help="Natural-language human command, e.g. 'bring me the red mug'. "
                        "If omitted, you'll be prompted for it interactively.")
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--output_dir", default=None, help="Default: outputs/task_plans/")
    p.add_argument("--names_only", action="store_true",
                   help="Give Gemini only the names in each receptacle, without relations (the baseline)")
    p.add_argument("--searched", nargs="*", default=[],
                   help="Node ids already visited without finding the target; grounding picks another place "
                        "(task_planning/object_search.py)")
    p.add_argument("--robot_xy", nargs=2, type=float, default=None,
                   help="where the robot stands (map frame), for the belief-search baseline (env TASK_BELIEF=1)")
    p.add_argument("--hypotheses", action="store_true",
                   help="also offer <scene>_hypotheses.json's appeared hypotheses as places (env TASK_HYPOTHESES=1)")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_arg_parser().parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    cfg = yaml.safe_load(config_path.read_text())

    # the pickled scene_graph contains dovsg.memory.scene_graph.graph.ObjectNode
    # instances -- dovsg must be importable before unpickling it.
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])

    command = args.command
    if not command:
        command = input("What should the robot bring / where should it go? ").strip()
        if not command:
            logger.error("No command given. Exiting.")
            return

    tp_cfg = cfg.get("task_planning", {})
    # TASK_LLM=ollama plans with the local model only; otherwise Gemini, and the local model when
    # Gemini has no key or its quota runs out (an Ollama server must be up: OLLAMA_MODELS=<dir> ollama serve)
    ollama = OllamaClient(model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
                          host=os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    if os.environ.get("TASK_LLM", "gemini") == "ollama":
        client = ollama
    else:
        client = GeminiClient(api_key=tp_cfg.get("gemini_api_key", ""), model=tp_cfg.get("model", "gemini-2.5-flash"))
        if client.is_stub and not ollama.is_stub:
            logger.warning("Gemini has no/invalid API key -- planning with Ollama %s.", ollama.model)
            client = ollama
        elif client.is_stub:
            logger.warning("Gemini client in stub mode (no/invalid API key) -- returning a placeholder plan.")

    # TASK_HYPOTHESES=1 (or --hypotheses): also offer the scene's recognition-free change hypotheses
    # (<scene>_hypotheses.json next to the pkl; appeared ones, prompt rule 8) as places to go
    hyps = args.hypotheses or os.environ.get("TASK_HYPOTHESES", "") not in ("", "0")

    # TASK_REGION_SCORES: task_planning/region_pictures.py's output for this target
    scores = os.environ.get("TASK_REGION_SCORES", "")
    scores = json.loads(Path(scores).read_text()) if scores and Path(scores).exists() else None

    # TASK_HYP_FIRST=0: leave their order among the places to the LLM (ablation)
    def run(c):
        for attempt in range(2):     # an answer without a parseable CALL line (a small local model): ask once more
            try:
                return plan(Path(args.scene_graph), command, c, semantic_decoding_cfg=cfg.get("semantic_decoding"),
                            with_relations=not args.names_only, searched=tuple(args.searched), hypotheses=hyps,
                            hypotheses_first=os.environ.get("TASK_HYP_FIRST", "1") != "0",
                            belief=os.environ.get("TASK_BELIEF", "0") == "1",
                            robot_xy=tuple(args.robot_xy) if args.robot_xy else None, region_scores=scores)
            except ValueError as e:
                if attempt or "Every node" in str(e):
                    raise
                logger.warning("Unusable answer (%s); asking again.", str(e)[:100])

    t0 = time.time()
    try:
        task_plan = run(client)
    except Exception as e:  # noqa: BLE001 -- only quota, overload and network errors are retried below
        # quota used up, Gemini overloaded (503 "high demand" stopped a test run once), or Gemini
        # unreachable (a DNS failure on the server stopped a search once)
        quota = any(k in str(e) for k in ("429", "RESOURCE_EXHAUSTED", "quota", "500", "503", "UNAVAILABLE",
                                          "INTERNAL", "overloaded")) or any(
            "ConnectError" in type(x).__name__ or "Timeout" in type(x).__name__ for x in (e, e.__cause__, e.__context__) if x)
        if client is ollama or not quota or ollama.is_stub:
            raise
        logger.warning("Gemini failed (%s) -- retrying with Ollama %s.", str(e)[:120], ollama.model)
        client = ollama
        task_plan = run(client)
    logger.info("Task planning took %.1f s (%s)", time.time() - t0, getattr(client, "model", "?"))

    print(f"\nCommand   : {task_plan.command}")
    print(f"Room      : {task_plan.room}")
    print(f"Thought   : {task_plan.thought}")
    print(f"Target    : {task_plan.receptacle_id} ({task_plan.receptacle_class})")
    print(f"Navigate to: {task_plan.navigation_target}\n")

    out_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "outputs" / "task_plans"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task_plan.room}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(task_plan.to_dict(), indent=2))
    logger.info(f"Saved task plan: {out_path}")


if __name__ == "__main__":
    main()
