#include <gtest/gtest.h>

#include "scene_graph_nav/stale_tracker.hpp"

using scene_graph_nav::Decision;
using scene_graph_nav::ObjectStatus;
using scene_graph_nav::StaleTracker;
using scene_graph_nav::TrackerConfig;
using scene_graph_nav::Vec3;

namespace
{
StaleTracker tracker_with_target(double t0 = 0.0)
{
  TrackerConfig cfg;
  cfg.move_threshold_m = 0.3;
  cfg.min_resend_interval_s = 2.0;
  StaleTracker tr(cfg);
  tr.set_target("cup_0", "map", {1.0, 1.0, 0.8}, t0);
  return tr;
}
}  // namespace

TEST(StaleTracker, IgnoresOtherObjectsAndNoTarget)
{
  StaleTracker empty;
  EXPECT_EQ(empty.on_update("cup_0", ObjectStatus::kStale, "map", {}, 10.0), Decision::kNone);

  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("plate_1", ObjectStatus::kStale, "map", {5, 5, 0}, 10.0), Decision::kNone);
  EXPECT_EQ(tr.on_update("plate_1", ObjectStatus::kRemoved, "map", {}, 10.0), Decision::kNone);
  EXPECT_TRUE(tr.has_target());
}

TEST(StaleTracker, ActiveWithoutMoveKeepsGoal)
{
  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kActive, "map", {1.1, 1.0, 0.8}, 10.0), Decision::kNone);
  EXPECT_FALSE(tr.stale());
}

TEST(StaleTracker, NewlyStaleResendsToBestGuess)
{
  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {1.0, 1.0, 0.8}, 10.0), Decision::kResend);
  EXPECT_TRUE(tr.stale());
  tr.mark_sent(10.0);
  // still stale, same place: nothing new
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {1.0, 1.0, 0.8}, 20.0), Decision::kNone);
}

TEST(StaleTracker, StaleSeenAgainElsewhereResends)
{
  auto tr = tracker_with_target();
  ASSERT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {1.0, 1.0, 0.8}, 10.0), Decision::kResend);
  tr.mark_sent(10.0);
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kActive, "map", {3.0, 1.0, 0.8}, 20.0), Decision::kResend);
  EXPECT_FALSE(tr.stale());
  EXPECT_DOUBLE_EQ(tr.position().x, 3.0);
}

TEST(StaleTracker, MovedObjectResends)
{
  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kActive, "map", {1.0, 1.5, 0.8}, 10.0), Decision::kResend);
  EXPECT_DOUBLE_EQ(tr.position().y, 1.5);
}

TEST(StaleTracker, FrameChangeCountsAsMove)
{
  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kActive, "sg_map", {1.0, 1.0, 0.8}, 10.0), Decision::kResend);
  EXPECT_EQ(tr.frame(), "sg_map");
}

TEST(StaleTracker, RemovedCancelsAndClears)
{
  auto tr = tracker_with_target();
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kRemoved, "map", {}, 10.0), Decision::kCancel);
  EXPECT_FALSE(tr.has_target());
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {}, 11.0), Decision::kNone);
}

TEST(StaleTracker, RateLimitHoldsResendUntilPoll)
{
  auto tr = tracker_with_target(/*t0=*/0.0);
  // 1 s after the first send: held back
  EXPECT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {1.0, 1.0, 0.8}, 1.0), Decision::kNone);
  EXPECT_TRUE(tr.pending());
  EXPECT_EQ(tr.poll(1.5), Decision::kNone);
  EXPECT_EQ(tr.poll(2.5), Decision::kResend);
  tr.mark_sent(2.5);
  EXPECT_FALSE(tr.pending());
  EXPECT_EQ(tr.poll(10.0), Decision::kNone);
}

TEST(StaleTracker, NewTargetResetsState)
{
  auto tr = tracker_with_target();
  ASSERT_EQ(tr.on_update("cup_0", ObjectStatus::kStale, "map", {1.0, 1.0, 0.8}, 1.0), Decision::kNone);
  tr.set_target("plate_1", "map", {0, 0, 0}, 1.0);
  EXPECT_FALSE(tr.stale());
  EXPECT_FALSE(tr.pending());
  EXPECT_EQ(tr.id(), "plate_1");
}
