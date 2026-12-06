"""Nav2 for the Go2 in Isaac Sim, driven by scene_graph_nav.

Starts:
- the Nav2 servers (map, planner, controller, behaviours, BT navigator,
  velocity smoother) with config/nav2_go2.yaml and behavior_trees/navigate_go2.xml;
- depth_to_cloud, which feeds the ZED depth camera to the costmaps;
- a static transform map -> scene_graph from the map export's info JSON;
- scene_graph_nav, unless start_scene_graph_nav:=false.

The map comes from the scene graph:

    python -m navigation.nav2_map --scene_graph outputs/scene_graphs/<scene>.pkl \\
        --scene_dir data/processed/<scene> --out <dir>
    ros2 launch scene_graph_nav go2_nav2.launch.py map:=<dir>/map.yaml \\
        task_plan:=outputs/task_plans/<plan>.json

Targets (task plans and scene_graph/target messages) are in the scene-graph
frame, `scene_graph`; Nav2 works in the sim frame, `map`. Localisation is the
sim's ground-truth TF.
"""
import json
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

NAV2_NODES = ["map_server", "planner_server", "controller_server", "behavior_server",
              "bt_navigator", "velocity_smoother"]


def matrix_to_quaternion(m):
    """3x3 rotation (nested lists) -> (x, y, z, w)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)


def scene_graph_tf(context):
    """map -> scene_graph from <map>_info.json's map_to_sim (p_map = T @ p_scene_graph)."""
    map_yaml = LaunchConfiguration("map").perform(context)
    info = LaunchConfiguration("map_info").perform(context) or \
        os.path.splitext(map_yaml)[0] + "_info.json"
    T = json.load(open(info))["map_to_sim"]
    qx, qy, qz, qw = matrix_to_quaternion([row[:3] for row in T[:3]])
    args = ["--x", str(T[0][3]), "--y", str(T[1][3]), "--z", str(T[2][3]),
            "--qx", str(qx), "--qy", str(qy), "--qz", str(qz), "--qw", str(qw),
            "--frame-id", "map", "--child-frame-id", "scene_graph"]
    return [Node(package="tf2_ros", executable="static_transform_publisher", name="scene_graph_tf",
                 arguments=args, parameters=[{"use_sim_time": True}])]


def generate_launch_description():
    share = get_package_share_directory("scene_graph_nav")
    params = LaunchConfiguration("params_file")
    sim_time = {"use_sim_time": True}

    def nav2(pkg, exe, extra=None, remap=()):
        return Node(package=pkg, executable=exe, name=exe, output="screen",
                    parameters=[params, sim_time, extra or {}], remappings=list(remap))

    return LaunchDescription([
        DeclareLaunchArgument("map", description="map_server YAML from navigation/nav2_map.py"),
        DeclareLaunchArgument("map_info", default_value="",
                              description="its info JSON; default <map stem>_info.json"),
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "nav2_go2.yaml")),
        DeclareLaunchArgument("behavior_tree",
                              default_value=os.path.join(share, "behavior_trees", "navigate_go2.xml")),
        DeclareLaunchArgument("cmd_vel_topic", default_value="/unitree_go2/cmd_vel"),
        DeclareLaunchArgument("task_plan", default_value="",
                              description="task plan JSON; empty = wait for scene_graph/target"),
        DeclareLaunchArgument("start_scene_graph_nav", default_value="true"),

        nav2("nav2_map_server", "map_server",
             {"yaml_filename": ParameterValue(LaunchConfiguration("map"), value_type=str)}),
        nav2("nav2_planner", "planner_server"),
        nav2("nav2_controller", "controller_server", remap=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_behaviors", "behavior_server", remap=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_bt_navigator", "bt_navigator",
             {"default_nav_to_pose_bt_xml": ParameterValue(LaunchConfiguration("behavior_tree"), value_type=str)}),
        nav2("nav2_velocity_smoother", "velocity_smoother",
             remap=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", LaunchConfiguration("cmd_vel_topic"))]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", output="screen",
             parameters=[{**sim_time, "autostart": True, "node_names": NAV2_NODES, "bond_timeout": 0.0}]),

        Node(package="scene_graph_nav", executable="depth_to_cloud.py", name="depth_to_cloud",
             output="screen", parameters=[sim_time]),
        OpaqueFunction(function=scene_graph_tf),
        Node(package="scene_graph_nav", executable="scene_graph_nav_node", name="scene_graph_nav",
             output="screen", condition=IfCondition(LaunchConfiguration("start_scene_graph_nav")),
             parameters=[os.path.join(share, "config", "scene_graph_nav.yaml"), sim_time, {
                 "plan_frame": "scene_graph",
                 "global_frame": "map",
                 "robot_base_frame": "unitree_go2/base_link",
                 # Nav2 can take a while to activate in the sim: keep retrying the goal.
                 "send_timeout_s": 120.0,
                 "task_plan_path": ParameterValue(LaunchConfiguration("task_plan"), value_type=str),
             }]),
    ])
