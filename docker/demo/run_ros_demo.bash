#!/bin/bash
# Headless ROS 1 demo: roscore (port ${ROS_MASTER_PORT:-11410}) + map_server (bundled maze map)
# + epic_navigation_node (harmonic, no rviz) + ros_demo_client.py.
set -e
source /catkin_ws/devel/setup.bash
PORT=${ROS_MASTER_PORT:-11410}
MAP=${EPIC_ROS_MAP:-/epic/maps/maze.yaml}
export ROS_MASTER_URI=http://localhost:${PORT}
export ROS_HOSTNAME=localhost
roscore -p "${PORT}" > /tmp/roscore.log 2>&1 &
for i in $(seq 1 30); do rosparam list >/dev/null 2>&1 && break; sleep 1; done
rosrun map_server map_server "${MAP}" > /tmp/map_server.log 2>&1 &
rosrun epic epic_navigation_node _algorithm:=harmonic _rviz_support:=false \
    _steps_per_update:=${EPIC_ROS_STEPS:-200} _update_rate:=${EPIC_ROS_RATE:-50} \
    _sub_occupancy_grid:=/map _srv_add_goals:=add_goals _srv_remove_goals:=remove_goals \
    _srv_set_cells:=set_cells _srv_compute_path:=compute_path 2>&1 | sed 's/^/[node] /' &
set +e
python3 /epic/docker/demo/ros_demo_client.py
rc=$?
kill %3 %2 %1 2>/dev/null; pkill -f epic_navigation_node; sleep 1
exit $rc
