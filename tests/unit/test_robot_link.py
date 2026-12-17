import pytest

rosbags = pytest.importorskip("rosbags")

from robot_link.link import key_of  # noqa: E402


def test_topic_to_zenoh_key():
    assert key_of("/task/status") == "task/status"
    assert key_of("/zed/zed_node/rgb/color/rect/image/compressed") == "zed/zed_node/rgb/color/rect/image/compressed"


def test_string_cdr_round_trip_matches_ros():
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS2_JAZZY)
    msg = store.types["std_msgs/msg/String"](data='{"id": 1, "text": "find the vase"}')
    raw = bytes(store.serialize_cdr(msg, "std_msgs/msg/String"))
    # CDR little-endian header, then a length-prefixed, NUL-terminated string (what ROS 2 sends)
    assert raw[:4] == b"\x00\x01\x00\x00"
    assert int.from_bytes(raw[4:8], "little") == len(msg.data) + 1
    assert store.deserialize_cdr(raw, "std_msgs/msg/String").data == msg.data
