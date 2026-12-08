// Decides when a navigation goal must be resent or cancelled because the
// scene graph changed its view of the target object.
//
// Plain C++ (no ROS types), so the rules are unit-tested without a node.
#pragma once

#include <string>

namespace scene_graph_nav
{

struct Vec3
{
  double x = 0.0, y = 0.0, z = 0.0;
};

enum class ObjectStatus { kActive, kStale, kRemoved };

enum class Decision
{
  kNone,    // keep the current goal
  kResend,  // send a new goal to position()
  kCancel,  // cancel the goal: the target is gone
};

struct TrackerConfig
{
  double move_threshold_m = 0.3;      // an active object that moved this far gets a new goal
  double min_resend_interval_s = 2.0; // resends closer together than this wait for poll()
};

class StaleTracker
{
public:
  explicit StaleTracker(TrackerConfig config = {});

  // Starts tracking a new target; counts as a send at `now_s`.
  void set_target(const std::string & id, const std::string & frame, const Vec3 & pos, double now_s);
  void clear();

  // An update for scene-graph object `id`, centroid `pos` in `frame`.
  //  - not the target: kNone
  //  - removed: kCancel, and the target is cleared
  //  - newly marked stale: kResend to the graph's current best guess
  //  - active and moved more than move_threshold_m (incl. a stale object
  //    seen again elsewhere): kResend
  // A resend due within min_resend_interval_s of the last send returns kNone
  // and stays pending; poll() releases it.
  Decision on_update(
    const std::string & id, ObjectStatus status, const std::string & frame, const Vec3 & pos,
    double now_s);

  // kResend if a held-back resend is now due, else kNone.
  Decision poll(double now_s);

  // Records that the node sent a goal to position() at `now_s`.
  void mark_sent(double now_s);

  bool has_target() const {return has_target_;}
  bool stale() const {return stale_;}
  bool pending() const {return pending_;}
  const std::string & id() const {return id_;}
  const std::string & frame() const {return frame_;}
  const Vec3 & position() const {return pos_;}

private:
  Decision request_resend(double now_s);

  TrackerConfig config_;
  bool has_target_ = false;
  bool stale_ = false;
  bool pending_ = false;
  std::string id_;
  std::string frame_;
  Vec3 pos_;
  double last_send_s_ = 0.0;
};

}  // namespace scene_graph_nav
