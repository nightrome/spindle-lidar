#!/bin/bash
# Build the ROS 2 nodes of Spindle and check them with check_nodes.py, in a ROS 2 container (ros:humble or
# ros:jazzy), from the root of the repository. The CI job ros2-nodes runs it, and it runs locally the same way:
#     docker run --rm -v "$PWD":/spindle -w /spindle ros:jazzy bash ros2/ci.sh
# The steps are those of the section "ROS 2 nodes" of the README.
set -eo pipefail
source /opt/ros/"$ROS_DISTRO"/setup.bash
apt-get update -qq
apt-get install -y -qq python3-pip python3-colcon-common-extensions ros-"$ROS_DISTRO"-point-cloud-interfaces > /dev/null
if [ "$ROS_DISTRO" = "humble" ]; then
    # The pip of Ubuntu 22.04 cannot install Spindle.
    python3 -m pip install -q --upgrade pip
    PIP_FLAGS=""
else
    PIP_FLAGS="--break-system-packages"
fi
# ROS is built against NumPy 1.
python3 -m pip install -q $PIP_FLAGS ".[rosbag,test]" "numpy<2"
rm -rf /tmp/ros2_ws && mkdir -p /tmp/ros2_ws/src && cp -r ros2/spindle_lidar_ros /tmp/ros2_ws/src/
(cd /tmp/ros2_ws && colcon build --packages-select spindle_lidar_ros > /dev/null)
source /tmp/ros2_ws/install/setup.bash
python3 ros2/check_nodes.py
