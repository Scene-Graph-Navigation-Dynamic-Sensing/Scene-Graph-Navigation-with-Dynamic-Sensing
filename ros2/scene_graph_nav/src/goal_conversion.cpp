#include "scene_graph_nav/goal_conversion.hpp"

#include <cmath>

#include <nlohmann/json.hpp>

#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Vector3.h"

namespace scene_graph_nav
{

namespace
{
void set_error(std::string * error, const std::string & msg)
{
  if (error) {
    *error = msg;
  }
}
}  // namespace

std::optional<Target> parse_task_plan(
  const std::string & json_text, const std::string & plan_frame, std::string * error)
{
  const auto plan = nlohmann::json::parse(json_text, nullptr, /*allow_exceptions=*/false);
  if (plan.is_discarded() || !plan.is_object()) {
    set_error(error, "task plan is not a JSON object");
    return std::nullopt;
  }
  const auto nav = plan.find("navigation_target");
  if (nav == plan.end() || nav->is_null()) {
    set_error(error, "task plan has no navigation_target (grounding failed?)");
    return std::nullopt;
  }
  if (!nav->is_array() || nav->size() != 3) {
    set_error(error, "navigation_target must be [x, y, z]");
    return std::nullopt;
  }
  for (const auto & v : *nav) {
    if (!v.is_number()) {
      set_error(error, "navigation_target must hold numbers");
      return std::nullopt;
    }
  }

  Target t;
  t.id = plan.value("receptacle_id", std::string{});
  t.frame = plan_frame;
  t.position.x = (*nav)[0].get<double>();
  t.position.y = (*nav)[1].get<double>();
  t.position.z = (*nav)[2].get<double>();
  return t;
}

geometry_msgs::msg::Point transform_point(
  const geometry_msgs::msg::Point & point, const geometry_msgs::msg::TransformStamped & transform)
{
  const auto & r = transform.transform.rotation;
  const auto & tr = transform.transform.translation;
  const tf2::Quaternion q(r.x, r.y, r.z, r.w);
  const tf2::Vector3 v = tf2::quatRotate(q, tf2::Vector3(point.x, point.y, point.z)) +
    tf2::Vector3(tr.x, tr.y, tr.z);
  geometry_msgs::msg::Point out;
  out.x = v.x();
  out.y = v.y();
  out.z = v.z();
  return out;
}

geometry_msgs::msg::PoseStamped make_goal(
  const geometry_msgs::msg::Point & target,
  const std::optional<geometry_msgs::msg::Point> & robot,
  double standoff, const std::string & frame)
{
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = frame;
  double x = target.x, y = target.y, yaw = 0.0;

  if (robot) {
    const double dx = target.x - robot->x, dy = target.y - robot->y;
    const double dist = std::hypot(dx, dy);
    if (dist > 1e-6) {
      yaw = std::atan2(dy, dx);
    }
    if (dist <= standoff) {
      x = robot->x;
      y = robot->y;
    } else if (standoff > 0.0) {
      x = target.x - standoff * dx / dist;
      y = target.y - standoff * dy / dist;
    }
  }

  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  goal.pose.position.x = x;
  goal.pose.position.y = y;
  goal.pose.position.z = 0.0;
  goal.pose.orientation.x = q.x();
  goal.pose.orientation.y = q.y();
  goal.pose.orientation.z = q.z();
  goal.pose.orientation.w = q.w();
  return goal;
}

double yaw_of(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

}  // namespace scene_graph_nav
