// Turning a scene-graph target into a Nav2 goal pose.
//
// Pure functions, no node: the scene_graph_nav node calls them and the
// gtests exercise them directly.
#pragma once

#include <optional>
#include <string>

#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"

namespace scene_graph_nav
{

// A navigation target: one scene-graph node and its centroid in `frame`.
struct Target
{
  std::string id;
  std::string frame;
  geometry_msgs::msg::Point position;
};

// Parses a task plan written by scripts/run_task_planning.py
// (task_planning/planner.py TaskPlan.to_dict()): uses "receptacle_id" and
// "navigation_target" ([x, y, z]). The plan has no frame, so the target gets
// `plan_frame`. Returns nullopt and fills `error` when the JSON does not parse,
// navigation_target is null (grounding failed) or is not three numbers.
std::optional<Target> parse_task_plan(
  const std::string & json_text, const std::string & plan_frame, std::string * error);

// Applies a tf2 transform (target frame <- source frame) to a point.
geometry_msgs::msg::Point transform_point(
  const geometry_msgs::msg::Point & point, const geometry_msgs::msg::TransformStamped & transform);

// Builds the goal pose for an object at `target` (both points in the Nav2
// global frame, `frame`). The object centroid is inside an obstacle, so the
// goal stops `standoff` metres short of it on the line from the robot, facing
// the object. If the robot is already within `standoff`, the goal is where the
// robot stands, turned to face the object. Without a robot pose the goal is
// the centroid itself with yaw 0. Navigation is planar: goal z is 0.
geometry_msgs::msg::PoseStamped make_goal(
  const geometry_msgs::msg::Point & target,
  const std::optional<geometry_msgs::msg::Point> & robot,
  double standoff, const std::string & frame);

// Yaw (rad) of a planar quaternion.
double yaw_of(const geometry_msgs::msg::Quaternion & q);

}  // namespace scene_graph_nav
