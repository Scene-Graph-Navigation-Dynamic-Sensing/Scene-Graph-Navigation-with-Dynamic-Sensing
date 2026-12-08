#include "scene_graph_nav/stale_tracker.hpp"

#include <cmath>

namespace scene_graph_nav
{

StaleTracker::StaleTracker(TrackerConfig config)
: config_(config) {}

void StaleTracker::set_target(
  const std::string & id, const std::string & frame, const Vec3 & pos, double now_s)
{
  has_target_ = true;
  stale_ = false;
  pending_ = false;
  id_ = id;
  frame_ = frame;
  pos_ = pos;
  last_send_s_ = now_s;
}

void StaleTracker::clear()
{
  has_target_ = false;
  stale_ = false;
  pending_ = false;
  id_.clear();
  frame_.clear();
}

Decision StaleTracker::on_update(
  const std::string & id, ObjectStatus status, const std::string & frame, const Vec3 & pos,
  double now_s)
{
  if (!has_target_ || id != id_) {
    return Decision::kNone;
  }
  if (status == ObjectStatus::kRemoved) {
    clear();
    return Decision::kCancel;
  }

  // Frames differ: the positions cannot be compared, so treat it as a move.
  const bool moved = frame != frame_ ||
    std::hypot(pos.x - pos_.x, pos.y - pos_.y, pos.z - pos_.z) > config_.move_threshold_m;
  const bool newly_stale = status == ObjectStatus::kStale && !stale_;
  stale_ = status == ObjectStatus::kStale;

  if (!newly_stale && !moved) {
    return Decision::kNone;
  }
  frame_ = frame;
  pos_ = pos;
  return request_resend(now_s);
}

Decision StaleTracker::poll(double now_s)
{
  if (!has_target_ || !pending_ || now_s - last_send_s_ < config_.min_resend_interval_s) {
    return Decision::kNone;
  }
  return Decision::kResend;
}

void StaleTracker::mark_sent(double now_s)
{
  pending_ = false;
  last_send_s_ = now_s;
}

Decision StaleTracker::request_resend(double now_s)
{
  pending_ = true;
  return poll(now_s);
}

}  // namespace scene_graph_nav
