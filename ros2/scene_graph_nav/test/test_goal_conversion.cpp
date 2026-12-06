#include <gtest/gtest.h>

#include <cmath>
#include <string>

#include "scene_graph_nav/goal_conversion.hpp"

using scene_graph_nav::make_goal;
using scene_graph_nav::parse_task_plan;
using scene_graph_nav::transform_point;
using scene_graph_nav::yaw_of;

namespace
{
geometry_msgs::msg::Point pt(double x, double y, double z = 0.0)
{
  geometry_msgs::msg::Point p;
  p.x = x;
  p.y = y;
  p.z = z;
  return p;
}
}  // namespace

TEST(ParseTaskPlan, ReadsTargetAndId)
{
  const std::string json = R"({
    "command": "go to the dining table", "room": "replica_room_2_final",
    "receptacle_id": "dining table_0", "receptacle_class": "dining table",
    "navigation_target": [1.5, -2.0, 0.7], "thought": "", "raw_response": ""})";
  std::string error;
  const auto t = parse_task_plan(json, "sg_map", &error);
  ASSERT_TRUE(t) << error;
  EXPECT_EQ(t->id, "dining table_0");
  EXPECT_EQ(t->frame, "sg_map");
  EXPECT_DOUBLE_EQ(t->position.x, 1.5);
  EXPECT_DOUBLE_EQ(t->position.y, -2.0);
  EXPECT_DOUBLE_EQ(t->position.z, 0.7);
}

TEST(ParseTaskPlan, RejectsBadPlans)
{
  std::string error;
  EXPECT_FALSE(parse_task_plan("not json", "map", &error));
  EXPECT_FALSE(error.empty());
  EXPECT_FALSE(parse_task_plan(R"({"receptacle_id": "a"})", "map", &error));
  EXPECT_FALSE(parse_task_plan(R"({"navigation_target": null})", "map", &error));
  EXPECT_FALSE(parse_task_plan(R"({"navigation_target": [1, 2]})", "map", &error));
  EXPECT_FALSE(parse_task_plan(R"({"navigation_target": [1, "a", 2]})", "map", &error));
  EXPECT_FALSE(parse_task_plan("[1, 2, 3]", "map", nullptr));  // null error pointer is fine
}

TEST(TransformPoint, AppliesRotationThenTranslation)
{
  geometry_msgs::msg::TransformStamped tf;
  tf.transform.translation.x = 1.0;
  tf.transform.translation.y = 2.0;
  // 90 degrees about z
  tf.transform.rotation.z = std::sin(M_PI / 4);
  tf.transform.rotation.w = std::cos(M_PI / 4);
  const auto p = transform_point(pt(1.0, 0.0, 0.5), tf);
  EXPECT_NEAR(p.x, 1.0, 1e-9);
  EXPECT_NEAR(p.y, 3.0, 1e-9);
  EXPECT_NEAR(p.z, 0.5, 1e-9);
}

TEST(MakeGoal, StopsShortFacingTheObject)
{
  const auto g = make_goal(pt(4.0, 0.0, 0.7), pt(0.0, 0.0), 1.0, "map");
  EXPECT_EQ(g.header.frame_id, "map");
  EXPECT_NEAR(g.pose.position.x, 3.0, 1e-9);
  EXPECT_NEAR(g.pose.position.y, 0.0, 1e-9);
  EXPECT_DOUBLE_EQ(g.pose.position.z, 0.0);  // planar
  EXPECT_NEAR(yaw_of(g.pose.orientation), 0.0, 1e-9);
}

TEST(MakeGoal, DiagonalApproach)
{
  const auto g = make_goal(pt(3.0, 4.0), pt(0.0, 0.0), 1.0, "map");  // 5 m away
  EXPECT_NEAR(g.pose.position.x, 2.4, 1e-9);
  EXPECT_NEAR(g.pose.position.y, 3.2, 1e-9);
  EXPECT_NEAR(yaw_of(g.pose.orientation), std::atan2(4.0, 3.0), 1e-9);
}

TEST(MakeGoal, AlreadyCloseTurnsInPlace)
{
  const auto g = make_goal(pt(0.0, 0.5), pt(0.0, 0.0), 1.0, "map");
  EXPECT_NEAR(g.pose.position.x, 0.0, 1e-9);
  EXPECT_NEAR(g.pose.position.y, 0.0, 1e-9);
  EXPECT_NEAR(yaw_of(g.pose.orientation), M_PI / 2, 1e-9);
}

TEST(MakeGoal, NoRobotPoseGoesToCentroid)
{
  const auto g = make_goal(pt(2.0, -1.0), std::nullopt, 1.0, "map");
  EXPECT_NEAR(g.pose.position.x, 2.0, 1e-9);
  EXPECT_NEAR(g.pose.position.y, -1.0, 1e-9);
  EXPECT_NEAR(yaw_of(g.pose.orientation), 0.0, 1e-9);
}

TEST(MakeGoal, OrientationIsUnitQuaternion)
{
  const auto q = make_goal(pt(-2.0, -3.0), pt(1.0, 1.0), 0.5, "map").pose.orientation;
  EXPECT_NEAR(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w, 1.0, 1e-9);
  EXPECT_DOUBLE_EQ(q.x, 0.0);
  EXPECT_DOUBLE_EQ(q.y, 0.0);
}
