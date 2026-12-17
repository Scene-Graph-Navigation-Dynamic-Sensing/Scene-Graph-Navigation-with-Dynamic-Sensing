#!/usr/bin/env python3
"""
robot_planner.py — The scene graph planner for the real Go2, on the server
==========================================================================
Answers the dashboard's command box (Go2-Jetson-Robot docs/task_topics.md)
over the Zenoh link (robot_link/), with no ROS on this machine:

  /task/command  {"id", "text"}  ->  ground the text in the scene graph with
                 Gemini (task_planning/planner.py, as run_task_planning.py)
  /task/goal     {"id", "x", "y", "z", "stop_distance", "node", "label"}
                 the target object in the map frame. The Jetson's task_goals
                 node picks a free place stop_distance from it, facing it, in
                 the robot's own map, and drives there with Nav2.
  /task/status   planning / failed / canceled here, walking / done from the
                 Jetson; a heartbeat every second while this runs.

The scene graph must be in the robot's map frame: built from a run that was
recorded while the robot used the same saved map (scripts/prepare_go2_bag.py
writes the poses in the slam map frame).

    python scripts/robot_planner.py --scene_graph outputs/scene_graphs/go2_lab1.pkl \\
        --config configs/pipeline_go2_real.yaml
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_link.link import RobotLink, tailscale_endpoint  # noqa: E402

NAME = "scene graph planner"
log = logging.getLogger("robot_planner")


def goal_message(task_id, plan, stop_distance: float) -> dict | None:
    """/task/goal payload for a TaskPlan, or None when the target has no usable position."""
    target = plan.navigation_target
    if not target or len(target) < 2 or not all(math.isfinite(float(v)) for v in target[:3]):
        return None
    x, y = float(target[0]), float(target[1])
    z = float(target[2]) if len(target) > 2 else 0.0
    return {"id": task_id, "x": round(x, 3), "y": round(y, 3), "z": round(z, 3),
            "stop_distance": stop_distance, "node": plan.receptacle_id, "label": plan.receptacle_class,
            "planner": NAME}


def make_client(cfg: dict):
    """Gemini, or the local Ollama model when TASK_LLM=ollama or Gemini has no key (as run_task_planning.py)."""
    from task_planning.gemini_client import GeminiClient
    from task_planning.ollama_client import OllamaClient
    tp = cfg.get("task_planning", {})
    ollama = OllamaClient(model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
                          host=os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    if os.environ.get("TASK_LLM", "gemini") == "ollama":
        return ollama
    client = GeminiClient(api_key=tp.get("gemini_api_key", ""), model=tp.get("model", "gemini-2.5-flash"))
    if client.is_stub and not ollama.is_stub:
        return ollama
    return client


class Planner:
    def __init__(self, link: RobotLink, scene_graph: Path, cfg: dict, stop_distance: float):
        self.link, self.scene_graph, self.cfg, self.stop_distance = link, scene_graph, cfg, stop_distance
        self.client = make_client(cfg)
        self.lock = threading.Lock()
        self.current = None        # id of the command being planned; a newer command or a cancel drops it
        if getattr(self.client, "is_stub", False):
            log.warning("No language model: Gemini has no key and Ollama is not running. Plans are placeholders.")

    def status(self, task_id, state: str, text: str) -> None:
        log.info("%s %s: %s", task_id, state, text)
        self.link.json_publish("/task/status", {"id": task_id, "state": state, "text": text[:300], "planner": NAME})

    def on_command(self, cmd: dict) -> None:
        task_id, text = cmd.get("id"), " ".join(str(cmd.get("text", "")).split())[:200]
        if not text:
            self.status(task_id, "failed", "Empty command.")
            return
        with self.lock:
            self.current = task_id
        self.status(task_id, "planning", f'Looking for "{text}" in the scene graph')
        threading.Thread(target=self.plan, args=(task_id, text), daemon=True).start()

    def on_cancel(self, cmd: dict) -> None:
        with self.lock:
            if self.current is not None and cmd.get("id") in (None, self.current):
                self.status(self.current, "canceled", "Stopped on request.")
                self.current = None
        # a goal already sent is the Jetson's: its task_goals node hears the same cancel

    def plan(self, task_id, text: str) -> None:
        from task_planning.planner import plan
        t0 = time.time()
        try:
            result = plan(self.scene_graph, text, self.client,
                          semantic_decoding_cfg=self.cfg.get("semantic_decoding"))
        except Exception as e:  # noqa: BLE001 -- any planning error is reported, the planner keeps running
            log.exception("planning failed")
            with self.lock:
                if self.current == task_id:
                    self.current = None
                    self.status(task_id, "failed", f"Could not plan: {e}")
            return
        goal = goal_message(task_id, result, self.stop_distance)
        with self.lock:
            if self.current != task_id:     # canceled, or a newer command came in
                log.info("%s: plan dropped (%s)", task_id, result.receptacle_id)
                return
            self.current = None
            if goal is None:
                self.status(task_id, "failed", f"{result.receptacle_id} has no position in the scene graph.")
                return
            why = f" ({result.thought})" if result.thought else ""
            self.status(task_id, "planning",
                        f"Chose {result.receptacle_id} ({result.receptacle_class}) in {time.time() - t0:.1f} s{why}")
            self.link.json_publish("/task/goal", goal)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_graph", required=True, help="outputs/scene_graphs/<scene>.pkl, in the robot's map frame")
    ap.add_argument("--config", default="configs/pipeline_go2_real.yaml")
    ap.add_argument("--stop_distance", type=float, default=1.0, help="metres short of the target to stand")
    ap.add_argument("--listen", default=None, help="Zenoh endpoint; default tcp/<Tailscale IP>:7447")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    cfg = yaml.safe_load(config_path.read_text())
    scene_graph = Path(args.scene_graph).resolve()
    if not scene_graph.exists():
        log.error("No scene graph at %s", scene_graph)
        return 1
    from object_fusion._dovsg_import import ensure_dovsg_importable
    ensure_dovsg_importable(cfg["external"]["scene_graph_generation_root"])   # the pickle holds dovsg nodes
    from scene_graph.storage.serializer import load_scene_graph
    nodes = load_scene_graph(scene_graph)["scene_graph"].object_nodes
    log.info("%s: %d objects", scene_graph.name, len(nodes))

    listen = args.listen or tailscale_endpoint()
    link = RobotLink(listen=listen)
    planner = Planner(link, scene_graph, cfg, args.stop_distance)
    link.json_subscribe("/task/command", planner.on_command)
    link.json_subscribe("/task/cancel", planner.on_cancel)
    log.info("listening on %s with %s", listen, getattr(planner.client, "model", "?"))
    try:
        while True:
            link.json_publish("/task/status", {"state": "idle", "planner": NAME})
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
