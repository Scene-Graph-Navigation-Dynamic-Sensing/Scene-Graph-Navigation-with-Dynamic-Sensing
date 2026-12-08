"""Launch scene_graph_nav with its YAML parameters.

    ros2 launch scene_graph_nav scene_graph_nav.launch.py \\
        task_plan:=outputs/task_plans/<room>_<ts>.json use_sim_time:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory("scene_graph_nav"), "config", "scene_graph_nav.yaml")

    params_file = LaunchConfiguration("params_file")
    task_plan = LaunchConfiguration("task_plan")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params,
                              description="YAML with scene_graph_nav parameters"),
        DeclareLaunchArgument("task_plan", default_value="",
                              description="Task plan JSON; empty = wait for scene_graph/target"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(
            package="scene_graph_nav",
            executable="scene_graph_nav_node",
            name="scene_graph_nav",
            output="screen",
            parameters=[
                params_file,
                {
                    "task_plan_path": ParameterValue(task_plan, value_type=str),
                    "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                },
            ],
        ),
    ])
