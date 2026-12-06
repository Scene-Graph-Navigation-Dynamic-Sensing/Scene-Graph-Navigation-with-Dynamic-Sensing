#include "scene_graph_nav/scene_graph_nav_node.hpp"

#include <chrono>
#include <fstream>
#include <sstream>

#include "scene_graph_nav/goal_conversion.hpp"
#include "tf2/exceptions.h"

namespace scene_graph_nav
{

namespace
{
ObjectStatus to_status(uint8_t s)
{
  switch (s) {
    case SceneGraphNavNode::SceneGraphObject::STATUS_STALE: return ObjectStatus::kStale;
    case SceneGraphNavNode::SceneGraphObject::STATUS_REMOVED: return ObjectStatus::kRemoved;
    default: return ObjectStatus::kActive;
  }
}

Vec3 to_vec(const geometry_msgs::msg::Point & p) {return {p.x, p.y, p.z};}

geometry_msgs::msg::Point to_point(const Vec3 & v)
{
  geometry_msgs::msg::Point p;
  p.x = v.x;
  p.y = v.y;
  p.z = v.z;
  return p;
}
}  // namespace

SceneGraphNavNode::SceneGraphNavNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("scene_graph_nav", options)
{
  const auto task_plan_path = declare_parameter<std::string>("task_plan_path", "");
  const auto plan_frame = declare_parameter<std::string>("plan_frame", "map");
  const auto target_topic = declare_parameter<std::string>("target_topic", "scene_graph/target");
  const auto updates_topic =
    declare_parameter<std::string>("object_updates_topic", "scene_graph/object_updates");
  const auto action_name = declare_parameter<std::string>("action_name", "navigate_to_pose");
  global_frame_ = declare_parameter<std::string>("global_frame", "map");
  robot_base_frame_ = declare_parameter<std::string>("robot_base_frame", "base_link");
  standoff_ = declare_parameter<double>("standoff_distance", 0.8);
  goal_timeout_s_ = declare_parameter<double>("goal_timeout_s", 180.0);
  send_timeout_s_ = declare_parameter<double>("send_timeout_s", 15.0);
  feedback_log_period_s_ = declare_parameter<double>("feedback_log_period_s", 2.0);
  behavior_tree_ = declare_parameter<std::string>("behavior_tree", "");
  TrackerConfig cfg;
  cfg.move_threshold_m = declare_parameter<double>("move_threshold_m", cfg.move_threshold_m);
  cfg.min_resend_interval_s =
    declare_parameter<double>("min_resend_interval_s", cfg.min_resend_interval_s);
  tracker_ = StaleTracker(cfg);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
  action_client_ = rclcpp_action::create_client<NavigateToPose>(this, action_name);

  target_sub_ = create_subscription<SceneGraphObject>(
    target_topic, rclcpp::QoS(10).reliable(),
    std::bind(&SceneGraphNavNode::on_target, this, std::placeholders::_1));
  update_sub_ = create_subscription<SceneGraphObject>(
    updates_topic, rclcpp::QoS(50).reliable(),
    std::bind(&SceneGraphNavNode::on_object_update, this, std::placeholders::_1));
  cancel_srv_ = create_service<std_srvs::srv::Trigger>(
    "~/cancel",
    std::bind(&SceneGraphNavNode::on_cancel, this, std::placeholders::_1, std::placeholders::_2));
  timer_ = create_wall_timer(
    std::chrono::milliseconds(100), std::bind(&SceneGraphNavNode::tick, this));

  if (!task_plan_path.empty()) {
    load_task_plan(task_plan_path, plan_frame);
  }
}

double SceneGraphNavNode::now_s() {return now().seconds();}

void SceneGraphNavNode::load_task_plan(const std::string & path, const std::string & plan_frame)
{
  std::ifstream in(path);
  if (!in) {
    RCLCPP_ERROR(get_logger(), "cannot read task plan %s", path.c_str());
    return;
  }
  std::stringstream buf;
  buf << in.rdbuf();
  std::string error;
  const auto target = parse_task_plan(buf.str(), plan_frame, &error);
  if (!target) {
    RCLCPP_ERROR(get_logger(), "task plan %s: %s", path.c_str(), error.c_str());
    return;
  }
  RCLCPP_INFO(
    get_logger(), "task plan target '%s' at (%.2f, %.2f, %.2f) in %s", target->id.c_str(),
    target->position.x, target->position.y, target->position.z, target->frame.c_str());
  tracker_.set_target(target->id, target->frame, to_vec(target->position), now_s());
  send_pending_ = true;
  send_pending_since_s_ = now_s();
}

void SceneGraphNavNode::on_target(const SceneGraphObject::SharedPtr msg)
{
  if (msg->status == SceneGraphObject::STATUS_REMOVED) {
    RCLCPP_WARN(get_logger(), "ignoring target '%s': marked removed", msg->id.c_str());
    return;
  }
  const std::string frame = msg->header.frame_id.empty() ? global_frame_ : msg->header.frame_id;
  RCLCPP_INFO(
    get_logger(), "new target '%s' (%s) at (%.2f, %.2f, %.2f) in %s", msg->id.c_str(),
    msg->class_name.c_str(), msg->centroid.x, msg->centroid.y, msg->centroid.z, frame.c_str());
  tracker_.set_target(msg->id, frame, to_vec(msg->centroid), now_s());
  send_pending_ = true;
  send_pending_since_s_ = now_s();
}

void SceneGraphNavNode::on_object_update(const SceneGraphObject::SharedPtr msg)
{
  const std::string frame = msg->header.frame_id.empty() ? global_frame_ : msg->header.frame_id;
  switch (tracker_.on_update(msg->id, to_status(msg->status), frame, to_vec(msg->centroid), now_s())) {
    case Decision::kCancel:
      cancel_goal("target '" + msg->id + "' removed from the scene graph");
      break;
    case Decision::kResend:
      RCLCPP_INFO(
        get_logger(), "target '%s' %s, resending goal to (%.2f, %.2f, %.2f)", msg->id.c_str(),
        tracker_.stale() ? "marked stale" : "moved", msg->centroid.x, msg->centroid.y,
        msg->centroid.z);
      send_pending_ = true;
      send_pending_since_s_ = now_s();
      break;
    case Decision::kNone:
      break;
  }
}

void SceneGraphNavNode::on_cancel(
  const std_srvs::srv::Trigger::Request::SharedPtr,
  std_srvs::srv::Trigger::Response::SharedPtr response)
{
  const bool had_goal = tracker_.has_target();
  cancel_goal("cancel requested");
  response->success = had_goal;
  response->message = had_goal ? "goal cancelled" : "no active goal";
}

void SceneGraphNavNode::tick()
{
  const double t = now_s();

  if (tracker_.poll(t) == Decision::kResend && !send_pending_) {
    send_pending_ = true;
    send_pending_since_s_ = t;
  }

  if (send_pending_ && tracker_.has_target() && t >= retry_after_s_) {
    if (send_goal()) {
      send_pending_ = false;
      tracker_.mark_sent(t);
    } else if (t - send_pending_since_s_ > send_timeout_s_) {
      RCLCPP_ERROR(
        get_logger(), "could not send goal for '%s' within %.1f s, giving up",
        tracker_.id().c_str(), send_timeout_s_);
      cancel_goal("send timeout");
    }
  }

  if (goal_handle_ && goal_timeout_s_ > 0.0 && t - goal_sent_s_ > goal_timeout_s_) {
    RCLCPP_ERROR(
      get_logger(), "goal for '%s' not reached within %.1f s", tracker_.id().c_str(),
      goal_timeout_s_);
    cancel_goal("goal timeout");
  }
}

std::optional<geometry_msgs::msg::Point> SceneGraphNavNode::robot_position()
{
  try {
    const auto tf = tf_buffer_->lookupTransform(global_frame_, robot_base_frame_, tf2::TimePointZero);
    geometry_msgs::msg::Point p;
    p.x = tf.transform.translation.x;
    p.y = tf.transform.translation.y;
    p.z = tf.transform.translation.z;
    return p;
  } catch (const tf2::TransformException & e) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "no robot pose (%s -> %s) yet: %s",
      global_frame_.c_str(), robot_base_frame_.c_str(), e.what());
    return std::nullopt;
  }
}

bool SceneGraphNavNode::send_goal()
{
  if (!action_client_->action_server_is_ready()) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "waiting for the NavigateToPose server");
    return false;
  }

  geometry_msgs::msg::Point target = to_point(tracker_.position());
  if (tracker_.frame() != global_frame_) {
    try {
      const auto tf = tf_buffer_->lookupTransform(global_frame_, tracker_.frame(), tf2::TimePointZero);
      target = transform_point(target, tf);
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "no transform %s -> %s yet: %s",
        tracker_.frame().c_str(), global_frame_.c_str(), e.what());
      return false;
    }
  }

  // The standoff and heading need the robot pose; Nav2 cannot plan without it either.
  const auto robot = robot_position();
  if (!robot) {
    return false;
  }

  NavigateToPose::Goal goal;
  goal.pose = make_goal(target, robot, standoff_, global_frame_);
  goal.pose.header.stamp = now();
  goal.behavior_tree = behavior_tree_;

  const uint64_t seq = ++goal_seq_;
  const std::string id = tracker_.id();
  auto options = rclcpp_action::Client<NavigateToPose>::SendGoalOptions();

  options.goal_response_callback = [this, seq, id](GoalHandle::SharedPtr handle) {
      if (seq != goal_seq_) {
        if (handle) {action_client_->async_cancel_goal(handle);}  // superseded before acceptance
        return;
      }
      if (!handle) {
        // Nav2 rejects goals until bt_navigator is active, which can come
        // after its action server appears: retry until the send timeout.
        if (now_s() - send_pending_since_s_ <= send_timeout_s_) {
          RCLCPP_WARN(get_logger(), "goal for '%s' rejected, retrying in 1 s", id.c_str());
          send_pending_ = true;
          retry_after_s_ = now_s() + 1.0;
          return;
        }
        RCLCPP_ERROR(get_logger(), "goal for '%s' rejected by the server, giving up", id.c_str());
        tracker_.clear();
        return;
      }
      goal_handle_ = handle;
      RCLCPP_INFO(get_logger(), "goal for '%s' accepted", id.c_str());
    };

  options.feedback_callback =
    [this, seq](GoalHandle::SharedPtr, const std::shared_ptr<const NavigateToPose::Feedback> fb) {
      if (seq != goal_seq_ || now_s() - last_feedback_log_s_ < feedback_log_period_s_) {
        return;
      }
      last_feedback_log_s_ = now_s();
      RCLCPP_INFO(
        get_logger(), "distance remaining %.2f m, %d recoveries", fb->distance_remaining,
        static_cast<int>(fb->number_of_recoveries));
    };

  options.result_callback = [this, seq, id](const GoalHandle::WrappedResult & result) {
      if (seq != goal_seq_) {
        return;  // a goal we replaced or cancelled
      }
      goal_handle_.reset();
      switch (result.code) {
        case rclcpp_action::ResultCode::SUCCEEDED:
          RCLCPP_INFO(get_logger(), "reached '%s'", id.c_str());
          break;
        case rclcpp_action::ResultCode::ABORTED:
          RCLCPP_ERROR(get_logger(), "navigation to '%s' aborted", id.c_str());
          break;
        case rclcpp_action::ResultCode::CANCELED:
          RCLCPP_WARN(get_logger(), "navigation to '%s' cancelled by another client", id.c_str());
          break;
        default:
          RCLCPP_ERROR(get_logger(), "navigation to '%s': unknown result", id.c_str());
      }
      tracker_.clear();
    };

  RCLCPP_INFO(
    get_logger(), "sending goal for '%s': (%.2f, %.2f) yaw %.2f in %s", id.c_str(),
    goal.pose.pose.position.x, goal.pose.pose.position.y, yaw_of(goal.pose.pose.orientation),
    global_frame_.c_str());
  goal_handle_.reset();  // Nav2 preempts the previous goal with this one
  goal_sent_s_ = now_s();
  action_client_->async_send_goal(goal, options);
  return true;
}

void SceneGraphNavNode::cancel_goal(const std::string & reason)
{
  ++goal_seq_;  // drop callbacks of the goal in flight; an unaccepted one is cancelled on response
  if (goal_handle_) {
    RCLCPP_WARN(get_logger(), "cancelling goal: %s", reason.c_str());
    action_client_->async_cancel_goal(goal_handle_);
    goal_handle_.reset();
  } else {
    RCLCPP_WARN(get_logger(), "dropping target: %s", reason.c_str());
  }
  tracker_.clear();
  send_pending_ = false;
}

}  // namespace scene_graph_nav
