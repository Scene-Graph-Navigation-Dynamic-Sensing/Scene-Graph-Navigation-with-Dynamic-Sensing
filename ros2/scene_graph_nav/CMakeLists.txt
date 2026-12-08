cmake_minimum_required(VERSION 3.8)
project(scene_graph_nav)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(scene_graph_nav_msgs REQUIRED)
find_package(nlohmann_json 3 REQUIRED)

# Goal conversion and the stale-object rules: no node, unit-tested directly.
add_library(scene_graph_nav_core src/goal_conversion.cpp src/stale_tracker.cpp)
target_include_directories(scene_graph_nav_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(scene_graph_nav_core geometry_msgs tf2)
target_link_libraries(scene_graph_nav_core nlohmann_json::nlohmann_json)

add_executable(scene_graph_nav_node src/main.cpp src/scene_graph_nav_node.cpp)
target_link_libraries(scene_graph_nav_node scene_graph_nav_core)
ament_target_dependencies(scene_graph_nav_node
  rclcpp rclcpp_action geometry_msgs nav2_msgs std_srvs tf2 tf2_ros scene_graph_nav_msgs)

install(TARGETS scene_graph_nav_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(TARGETS scene_graph_nav_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config behavior_trees DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/depth_to_cloud.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)

  ament_add_gtest(test_goal_conversion test/test_goal_conversion.cpp)
  target_link_libraries(test_goal_conversion scene_graph_nav_core)

  ament_add_gtest(test_stale_tracker test/test_stale_tracker.cpp)
  target_link_libraries(test_stale_tracker scene_graph_nav_core)

  add_launch_test(test/test_nav_launch.py TIMEOUT 120)
endif()

ament_package()
