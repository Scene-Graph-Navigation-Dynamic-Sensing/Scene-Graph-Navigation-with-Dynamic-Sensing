import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.prepare_go2_bag import TfTree, depth_to_metres, image_suffix, nearest, slerp


def tf_msg(parent, child, t_ns, xyz=(0, 0, 0), q=(0, 0, 0, 1)):
    return NS(header=NS(frame_id=parent, stamp=NS(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000)),
              child_frame_id=child,
              transform=NS(translation=NS(x=xyz[0], y=xyz[1], z=xyz[2]),
                           rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))


def yaw_q(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def tree():
    tf = TfTree(max_gap_s=0.2)
    # odom -> base_link moves 1 m along x over 1 s, turning 90 degrees.
    tf.add([tf_msg("odom", "base_link", 0, (0, 0, 0), yaw_q(0.0))], static=False)
    tf.add([tf_msg("odom", "base_link", 1_000_000_000, (1, 0, 0), yaw_q(math.pi / 2))], static=False)
    for k in range(1, 10):  # fill in so no gap exceeds max_gap
        t = k * 100_000_000
        tf.add([tf_msg("odom", "base_link", t, (k / 10, 0, 0), yaw_q(k / 10 * math.pi / 2))], static=False)
    tf.add([tf_msg("map", "odom", 0, (5, 0, 0))], static=False)
    tf.add([tf_msg("map", "odom", 1_000_000_000, (5, 0, 0))], static=False)
    # Camera 0.25 m ahead of the base, then the optical rotation (z forward, x right, y down).
    tf.add([tf_msg("base_link", "zed_camera_link", 0, (0.25, 0, 0))], static=True)
    tf.add([tf_msg("zed_camera_link", "cam_optical", 0, (0, 0, 0), (-0.5, 0.5, -0.5, 0.5))], static=True)
    tf.finalize()
    return tf


def test_chain_composes_mount_and_motion():
    T = tree().lookup("map", "cam_optical", 0)
    np.testing.assert_allclose(T[:3, 3], [5.25, 0, 0], atol=1e-9)
    # Optical z (viewing direction) points along the robot's forward x.
    np.testing.assert_allclose(T[:3, 2], [1, 0, 0], atol=1e-9)


def test_interpolates_between_samples():
    T = tree().lookup("odom", "base_link", 450_000_000)
    np.testing.assert_allclose(T[:3, 3], [0.45, 0, 0], atol=1e-9)
    yaw = math.atan2(T[1, 0], T[0, 0])
    assert yaw == pytest.approx(0.45 * math.pi / 2, abs=1e-6)


def test_end_of_run_rotation_reaches_camera():
    T = tree().lookup("map", "cam_optical", 1_000_000_000)
    np.testing.assert_allclose(T[:3, 3], [6, 0.25, 0], atol=1e-9)  # turned left, camera now along +y
    np.testing.assert_allclose(T[:3, 2], [0, 1, 0], atol=1e-9)


def test_no_pose_far_outside_recording_or_unknown_frame():
    tf = tree()
    assert tf.lookup("map", "cam_optical", 2_000_000_000) is None
    assert tf.lookup("map", "nowhere", 0) is None
    assert tf.lookup("odom", "base_link", 1_100_000_000) is not None  # within max_gap of the end


def test_gap_uses_nearest_sample_only_when_close():
    tf = TfTree(max_gap_s=0.2)
    tf.add([tf_msg("odom", "base_link", 0, (0, 0, 0))], static=False)
    tf.add([tf_msg("odom", "base_link", 1_000_000_000, (1, 0, 0))], static=False)
    tf.finalize()
    np.testing.assert_allclose(tf.lookup("odom", "base_link", 100_000_000)[:3, 3], [0, 0, 0])
    assert tf.lookup("odom", "base_link", 500_000_000) is None


def test_slerp_halfway():
    q = slerp(np.array(yaw_q(0.0)), np.array(yaw_q(math.pi / 2)), 0.5)
    np.testing.assert_allclose(q, yaw_q(math.pi / 4), atol=1e-9)


def test_depth_32fc1_with_row_padding_and_invalid_values():
    d = np.array([[1.5, np.nan, -np.inf, 0.0], [2.0, np.inf, 3.0, 0.0]], dtype="<f4")
    padded = np.zeros((2, 5), dtype="<f4")
    padded[:, :4] = d
    msg = NS(encoding="32FC1", is_bigendian=0, height=2, width=4, step=20,
             data=np.frombuffer(padded.tobytes(), dtype=np.uint8))
    out = depth_to_metres(msg)
    np.testing.assert_allclose(out, [[1.5, 0, 0, 0], [2.0, 0, 3.0, 0]])
    assert out.dtype == np.float32


def test_depth_16uc1_is_millimetres():
    d = np.array([[1000, 0], [2500, 65535]], dtype="<u2")
    msg = NS(encoding="16UC1", is_bigendian=0, height=2, width=2, step=4,
             data=np.frombuffer(d.tobytes(), dtype=np.uint8))
    np.testing.assert_allclose(depth_to_metres(msg), [[1.0, 0], [2.5, 65.535]])


def test_image_suffix_and_nearest():
    assert image_suffix(b"\xff\xd8\xff\xe0rest") == ".jpg"
    assert image_suffix(b"\x89PNG\r\n\x1a\nrest") == ".png"
    with pytest.raises(ValueError):
        image_suffix(b"GIF89a")
    assert nearest([10, 20, 30], 22, 5) == 20
    assert nearest([10, 20, 30], 25, 4) is None


def test_moved_enough_keyframes():
    from scripts.prepare_go2_bag import moved_enough
    import numpy as np
    a = np.eye(4)
    assert moved_enough(None, a, 0.25, 15)
    b = a.copy(); b[0, 3] = 0.1
    assert not moved_enough(a, b, 0.25, 15)
    b[0, 3] = 0.3
    assert moved_enough(a, b, 0.25, 15)
    c = np.eye(4); th = np.radians(20)
    c[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    assert moved_enough(a, c, 0.25, 15)
    assert not moved_enough(a, c, 0.25, 30)
    assert moved_enough(a, a, 0, 0)


def test_dynamic_edge_wins_over_static():
    def tr(parent, child, x, sec):
        return NS(header=NS(frame_id=parent, stamp=NS(sec=sec, nanosec=0)), child_frame_id=child,
                  transform=NS(translation=NS(x=x, y=0.0, z=0.0), rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0)))
    tf = TfTree(max_gap_s=2.0)
    tf.add([tr("odom", "base_link", 0.0, 0)], static=True)
    tf.add([tr("odom", "base_link", 1.0, 1), tr("odom", "base_link", 2.0, 2)], static=False)
    tf.finalize()
    assert tf.lookup("odom", "base_link", 1_500_000_000)[0, 3] == pytest.approx(1.5)
