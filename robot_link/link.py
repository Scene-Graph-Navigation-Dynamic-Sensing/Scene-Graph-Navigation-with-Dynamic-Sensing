"""Talk to the robot's ROS 2 topics over Zenoh, with no ROS installed here.

On the Jetson, zenoh-bridge-ros2dds (Go2-Jetson-Robot scripts/zenoh_link.sh) dials
this machine and carries the topics listed in its zenoh_robot.json5. A ROS topic
`/task/status` is the Zenoh key `task/status`; the payload is the CDR-serialized
message, which rosbags reads and writes without ROS.

    link = RobotLink(listen=tailscale_endpoint())
    link.subscribe("/task/command", "std_msgs/msg/String", on_command)
    link.publish("/task/status", "std_msgs/msg/String", link.string("..."))

Text topics carry JSON (Go2-Jetson-Robot docs/task_topics.md); json_publish and
json_subscribe wrap that.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

logger = logging.getLogger("robot_link")


def tailscale_endpoint(port: int = 7447) -> str:
    """tcp/<this machine's Tailscale IPv4>:<port>. Listening only there keeps the
    link off the public network: anyone who reaches it could talk to the robot."""
    import subprocess
    try:
        ip = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                            timeout=5, check=True).stdout.split()[0]
    except (OSError, subprocess.SubprocessError, IndexError) as e:
        raise RuntimeError("No Tailscale address here; pass the listen endpoint explicitly") from e
    return f"tcp/{ip}:{port}"


def key_of(topic: str) -> str:
    """ROS topic -> Zenoh key the bridge uses (no leading slash)."""
    return topic.strip("/")


class RobotLink:
    def __init__(self, listen: str, mode: str = "router"):
        import zenoh
        from rosbags.typesys import Stores, get_typestore

        self.store = get_typestore(Stores.ROS2_JAZZY)
        conf = zenoh.Config()
        conf.insert_json5("mode", json.dumps(mode))
        if listen:
            conf.insert_json5("listen/endpoints", json.dumps([listen]))
        self.session = zenoh.open(conf)
        self._pubs: dict[str, Any] = {}
        self._subs: list[Any] = []

    # Typed messages -----------------------------------------------------------

    def message(self, msgtype: str, **fields):
        return self.store.types[msgtype](**fields)

    def string(self, text: str):
        return self.message("std_msgs/msg/String", data=text)

    def encode(self, msg, msgtype: str) -> bytes:
        return bytes(self.store.serialize_cdr(msg, msgtype))

    def decode(self, payload: bytes, msgtype: str):
        return self.store.deserialize_cdr(payload, msgtype)

    def publish(self, topic: str, msgtype: str, msg) -> None:
        pub = self._pubs.get(topic)
        if pub is None:
            pub = self._pubs[topic] = self.session.declare_publisher(key_of(topic))
        pub.put(self.encode(msg, msgtype))

    def subscribe(self, topic: str, msgtype: str, callback: Callable[[Any], None]) -> None:
        def on_sample(sample):
            try:
                msg = self.decode(sample.payload.to_bytes(), msgtype)
            except Exception as e:  # a bad payload must not stop the link
                logger.warning("%s: cannot decode %s: %s", topic, msgtype, e)
                return
            callback(msg)
        self._subs.append(self.session.declare_subscriber(key_of(topic), on_sample))

    # JSON over std_msgs/String ----------------------------------------------------

    def json_publish(self, topic: str, payload: dict) -> None:
        self.publish(topic, "std_msgs/msg/String", self.string(json.dumps(payload)))

    def json_subscribe(self, topic: str, callback: Callable[[dict], None]) -> None:
        def on_text(msg):
            try:
                payload = json.loads(msg.data)
            except ValueError:
                payload = {"text": msg.data}
            if isinstance(payload, dict):
                callback(payload)
        self.subscribe(topic, "std_msgs/msg/String", on_text)

    def close(self) -> None:
        for sub in self._subs:
            sub.undeclare()
        self.session.close()
