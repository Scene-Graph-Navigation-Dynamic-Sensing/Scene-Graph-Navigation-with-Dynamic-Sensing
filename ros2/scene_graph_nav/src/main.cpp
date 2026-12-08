#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "scene_graph_nav/scene_graph_nav_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scene_graph_nav::SceneGraphNavNode>());
  rclcpp::shutdown();
  return 0;
}
