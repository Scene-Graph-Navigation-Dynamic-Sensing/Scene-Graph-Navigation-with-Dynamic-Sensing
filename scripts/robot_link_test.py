#!/usr/bin/env python3
"""Check the Zenoh link to the real robot, before the planner exists.

Run on the server (scene_graph env, `pip install eclipse-zenoh rosbags`):

    python scripts/robot_link_test.py            # listens on this machine's Tailscale IP, port 7447

and on the Jetson: Go2-Jetson-Robot scripts/zenoh_link.sh. This answers as a
planner on the dashboard's command topics: a heartbeat every second (the
dashboard then shows "Planner online (server link test)"), and every command is
echoed back as a "done" status with what the server received. It also prints
the rate of the robot topics that arrive (ZED colour, depth, odom, TF).
Nothing it sends moves the robot.
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_link.link import RobotLink, tailscale_endpoint  # noqa: E402

NAME = "server link test"
WATCH = {
    "/zed/zed_node/rgb/color/rect/image/compressed": "sensor_msgs/msg/CompressedImage",
    "/zed/zed_node/depth/depth_registered": "sensor_msgs/msg/Image",
    "/odom": "nav_msgs/msg/Odometry",
    "/tf": "tf2_msgs/msg/TFMessage",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default=None,
                    help="Zenoh endpoint; default tcp/<Tailscale IP>:7447. Avoid 0.0.0.0: it is public")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Ctrl+C)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("robot_link_test")

    listen = args.listen or tailscale_endpoint()
    link = RobotLink(listen=listen)
    counts = collections.Counter()
    lock = threading.Lock()

    def on_command(cmd: dict) -> None:
        log.info("command %s: %s", cmd.get("id"), cmd.get("text"))
        link.json_publish("/task/status", {"id": cmd.get("id"), "state": "planning",
                                           "text": "Received on the server", "planner": NAME})
        link.json_publish("/task/status", {"id": cmd.get("id"), "state": "done", "planner": NAME,
                                           "text": f'Server got "{cmd.get("text")}" (link test, robot not moved)'})

    def on_cancel(cmd: dict) -> None:
        log.info("cancel %s", cmd.get("id"))
        link.json_publish("/task/status", {"id": cmd.get("id"), "state": "canceled",
                                           "text": "Cancel received on the server", "planner": NAME})

    link.json_subscribe("/task/command", on_command)
    link.json_subscribe("/task/cancel", on_cancel)
    for topic, msgtype in WATCH.items():
        def count(msg, t=topic):
            with lock:
                counts[t] += 1
        link.subscribe(topic, msgtype, count)

    log.info("listening on %s; waiting for the Jetson bridge", listen)
    start = last = time.monotonic()
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            link.json_publish("/task/status", {"state": "idle", "planner": NAME})
            time.sleep(1.0)
            now = time.monotonic()
            if now - last >= 5:
                with lock:
                    rates = {t.split("/")[-1] if "zed" not in t else t.split("/")[3]: round(c / (now - last), 1)
                             for t, c in counts.items()}
                    counts.clear()
                log.info("robot topics (Hz): %s", rates or "none yet")
                last = now
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
