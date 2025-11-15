#!/bin/sh

docker run --rm -v ./catkin_ws:/home/nir-docker/catkin_ws sphere_morph:latest bash -c "cd /home/nir-docker/catkin_ws; rm -rf ./build ./devel; source /opt/ros/noetic/setup.bash; source /ros_vision_ws/devel/setup.bash; catkin_make -DCMAKE_BUILD_TYPE=Release" 