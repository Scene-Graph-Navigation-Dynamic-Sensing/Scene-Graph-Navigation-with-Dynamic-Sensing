"""launch_testing: scene_graph_nav against a fake NavigateToPose server.

Frames: map -> sg_map is a 1 m shift in x, robot (base_link) at the map
origin. The task plan puts the dining table at (2, 0) in sg_map, so (3, 0) in
map; with a 0.5 m standoff the first goal is (2.5, 0) facing +x.

Then, on scene_graph/object_updates:
  1. the table is marked stale with best guess (2, 2) in sg_map, i.e. (3, 2)
     in map: the node must resend, 0.5 m short of it on the robot's line;
  2. the table is removed: the node must cancel that goal.

The fake server accepts goals but never finishes them, so the node keeps its
target until the test ends.
"""
import json
import math
import os
import tempfile
import threading
import time
import unittest

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from scene_graph_nav_msgs.msg import SceneGraphObject

TARGET_ID = "dining table_0"
STANDOFF = 0.5

_plan = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
json.dump({
    "command": "go to the dining table", "room": "test", "receptacle_id": TARGET_ID,
    "receptacle_class": "dining table", "navigation_target": [2.0, 0.0, 0.7],
    "thought": "", "raw_response": "",
}, _plan)
_plan.close()


@pytest.mark.launch_test
def generate_test_description():
    static_tf = [
        launch_ros.actions.Node(
            package="tf2_ros", executable="static_transform_publisher", name=name,
            arguments=["--x", x, "--frame-id", "map", "--child-frame-id", child])
        for name, x, child in [("tf_sg_map", "1.0", "sg_map"), ("tf_base", "0.0", "base_link")]
    ]
    nav = launch_ros.actions.Node(
        package="scene_graph_nav", executable="scene_graph_nav_node", name="scene_graph_nav",
        output="screen",
        parameters=[{
            "task_plan_path": _plan.name,
            "plan_frame": "sg_map",
            "global_frame": "map",
            "robot_base_frame": "base_link",
            "standoff_distance": STANDOFF,
            "min_resend_interval_s": 0.0,
            "send_timeout_s": 30.0,
            "goal_timeout_s": 0.0,
        }],
    )
    return launch.LaunchDescription(
        static_tf + [nav, launch_testing.actions.ReadyToTest()]), {"nav": nav}


class FakeNav2(object):
    """NavigateToPose server that records goals and cancel requests. It rejects
    the first goal, as Nav2 does before bt_navigator is active."""

    def __init__(self, node):
        self.goals = []        # accepted goals' PoseStamped, in arrival order
        self.rejected = 0
        self.cancelled = []    # goal ids (bytes)
        self.lock = threading.Lock()
        self.server = ActionServer(
            node, NavigateToPose, "navigate_to_pose",
            execute_callback=lambda gh: NavigateToPose.Result(),
            goal_callback=self._on_goal,
            handle_accepted_callback=lambda gh: None,  # hold the goal: never executes or finishes
            cancel_callback=self._on_cancel)

    def _on_goal(self, goal):
        with self.lock:
            if self.rejected == 0:
                self.rejected += 1
                return GoalResponse.REJECT
            self.goals.append(goal.pose)
        return GoalResponse.ACCEPT

    def _on_cancel(self, goal_handle):
        with self.lock:
            self.cancelled.append(bytes(goal_handle.goal_id.uuid))
        return CancelResponse.ACCEPT


def yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class TestSceneGraphNav(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("fake_nav2")
        cls.fake = FakeNav2(cls.node)
        cls.updates = cls.node.create_publisher(SceneGraphObject, "scene_graph/object_updates", 50)
        cls.executor = MultiThreadedExecutor()
        cls.executor.add_node(cls.node)
        cls.spin = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.spin.start()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown()
        cls.node.destroy_node()
        rclpy.shutdown()
        os.unlink(_plan.name)

    def wait_for(self, cond, timeout=20.0, publish=None):
        end = time.time() + timeout
        while time.time() < end:
            if publish:
                publish()
            with self.fake.lock:
                if cond():
                    return True
            time.sleep(0.2)
        return False

    def update(self, status, x, y):
        msg = SceneGraphObject()
        msg.header.frame_id = "sg_map"
        msg.id = TARGET_ID
        msg.class_name = "dining table"
        msg.centroid.x, msg.centroid.y, msg.centroid.z = x, y, 0.7
        msg.status = status
        return lambda: self.updates.publish(msg)

    def test_goal_resend_and_cancel(self):
        # task plan -> first goal, transformed from sg_map to map
        self.assertTrue(self.wait_for(lambda: len(self.fake.goals) >= 1, timeout=30.0),
                        "no goal from the task plan")
        self.assertEqual(self.fake.rejected, 1, "the rejected first goal was not retried")
        g = self.fake.goals[0]
        self.assertEqual(g.header.frame_id, "map")
        self.assertAlmostEqual(g.pose.position.x, 3.0 - STANDOFF, places=3)
        self.assertAlmostEqual(g.pose.position.y, 0.0, places=3)
        self.assertAlmostEqual(yaw(g.pose.orientation), 0.0, places=3)

        # marked stale with a new best guess -> resend there
        self.assertTrue(self.wait_for(lambda: len(self.fake.goals) >= 2,
                                      publish=self.update(SceneGraphObject.STATUS_STALE, 2.0, 2.0)),
                        "no resend after the target was marked stale")
        g = self.fake.goals[1]
        d = math.hypot(3.0, 2.0)
        self.assertAlmostEqual(g.pose.position.x, 3.0 - STANDOFF * 3.0 / d, places=3)
        self.assertAlmostEqual(g.pose.position.y, 2.0 - STANDOFF * 2.0 / d, places=3)
        self.assertAlmostEqual(yaw(g.pose.orientation), math.atan2(2.0, 3.0), places=3)

        # removed -> the current goal is cancelled
        self.assertTrue(self.wait_for(lambda: len(self.fake.cancelled) >= 1,
                                      publish=self.update(SceneGraphObject.STATUS_REMOVED, 2.0, 2.0)),
                        "goal not cancelled after the target was removed")
        with self.fake.lock:
            self.assertEqual(len(self.fake.goals), 2, "no new goal after removal")


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_exit_code(self, proc_info, nav):
        launch_testing.asserts.assertExitCodes(proc_info, process=nav)
