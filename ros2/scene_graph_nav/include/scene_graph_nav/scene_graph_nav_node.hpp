// scene_graph_nav: sends a scene-graph object as a Nav2 NavigateToPose goal.
//
// Target sources:
//   - task_plan_path parameter: a task plan JSON from scripts/run_task_planning.py,
//     read once at start-up (frame: plan_frame)
//   - scene_graph/target topic: a SceneGraphObject, replaces any current goal
// Object updates (scene_graph/object_updates) for the current target resend
// the goal when it is marked stale or moves, and cancel it when removed.
#pragma once

#include <memory>
#include <optional>
#include <string>

#include "geometry_msgs/msg/point.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "scene_graph_nav/stale_tracker.hpp"
#include "scene_graph_nav_msgs/msg/scene_graph_object.hpp"
#include "std_srvs/srv/trigger.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

namespace scene_graph_nav
{

class SceneGraphNavNode : public rclcpp::Node
{
public:
  using NavigateToPose = nav2_msgs::action::NavigateToPose;
  using GoalHandle = rclcpp_action::ClientGoalHandle<NavigateToPose>;
  using SceneGraphObject = scene_graph_nav_msgs::msg::SceneGraphObject;

  explicit SceneGraphNavNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void load_task_plan(const std::string & path, const std::string & plan_frame);
  void on_target(const SceneGraphObject::SharedPtr msg);
  void on_object_update(const SceneGraphObject::SharedPtr msg);
  void on_cancel(
    const std_srvs::srv::Trigger::Request::SharedPtr,
    std_srvs::srv::Trigger::Response::SharedPtr response);
  void tick();

  // Sends a goal to the tracker's target. False if it cannot yet (no action
  // server or no transform); tick() retries until send_timeout_s.
  bool send_goal();
  void cancel_goal(const std::string & reason);
  std::optional<geometry_msgs::msg::Point> robot_position();
  double now_s();

  // parameters
  std::string global_frame_;
  std::string robot_base_frame_;
  double standoff_;
  double goal_timeout_s_;
  double send_timeout_s_;
  double feedback_log_period_s_;
  std::string behavior_tree_;

  StaleTracker tracker_;
  bool send_pending_ = false;      // a goal for the tracker's target still has to go out
  double send_pending_since_s_ = 0.0;
  double retry_after_s_ = 0.0;     // after a rejected goal, try again from this time
  uint64_t goal_seq_ = 0;          // callbacks of superseded goals carry an old seq and are ignored
  GoalHandle::SharedPtr goal_handle_;
  double goal_sent_s_ = 0.0;
  double last_feedback_log_s_ = -1e9;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr action_client_;
  rclcpp::Subscription<SceneGraphObject>::SharedPtr target_sub_;
  rclcpp::Subscription<SceneGraphObject>::SharedPtr update_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr cancel_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace scene_graph_nav
