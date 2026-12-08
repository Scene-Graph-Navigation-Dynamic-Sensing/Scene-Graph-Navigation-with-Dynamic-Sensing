#!/bin/bash
# Start the repo's go2_nav2.launch.py inside the sim container (host side).
# Needs the ros2/ packages built in repo_ws/ and a map from navigation/nav2_map.py in repo_map/.
# usage: start_nav2.sh [extra launch args, e.g. task_plan:=... start_scene_graph_nav:=true]
docker exec isaac-go2-ros2 bash -c "pkill -INT -f 'go2_nav2.launch.py|nav2_go2.launch.py'; sleep 4; pkill -9 -f 'nav2_|depth_to_cloud|min_cmd|lifecycle_manager|scene_graph_nav_node|scene_graph_tf'; true"
sleep 2
docker exec isaac-go2-ros2 rm -f /home/ubuntu/dataset/nav2_eval/repo_nav2.log
docker exec -d isaac-go2-ros2 bash -c "export PATH=/usr/sbin:/usr/bin:/sbin:/bin ROS_DOMAIN_ID=100 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; source /opt/ros/humble/setup.bash; source /home/ubuntu/dataset/nav2_eval/repo_ws/install/setup.bash; exec ros2 launch scene_graph_nav go2_nav2.launch.py map:=/home/ubuntu/dataset/nav2_eval/repo_map/map.yaml start_scene_graph_nav:=false $* > /home/ubuntu/dataset/nav2_eval/repo_nav2.log 2>&1"
for i in $(seq 60); do grep -q "Managed nodes are active" /home/ravindu/dataset/nav2_eval/repo_nav2.log 2>/dev/null && { echo nav2 active; exit 0; }; sleep 2; done
echo "nav2 did not come up"; tail -20 /home/ravindu/dataset/nav2_eval/repo_nav2.log; exit 1
