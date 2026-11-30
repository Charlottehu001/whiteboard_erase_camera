#!/usr/bin/env bash
# Choose the region of the whiteboard that the camera inspects (millimetres, whiteboard frame).
# Usage:  scripts/lab_roi.sh X_MIN Y_MIN X_MAX Y_MAX     only this rectangle
#         scripts/lab_roi.sh X1 Y1 X2 Y2 X3 Y3 ...       a polygon with 3 or more corners
#         scripts/lab_roi.sh clear                        the whole drawing area again
# The region stays active until changed. Check the result with scripts/lab_check.sh.
source /opt/ros/jazzy/setup.bash
if [ "$1" = clear ] || [ $# -eq 0 ]; then
    ros2 service call /whiteboard_camera/clear_roi std_srvs/srv/Trigger | tail -1
    exit
fi
data=$(printf '%s, ' "$@"); data="[${data%, }]"
ros2 topic pub --once -w 1 /whiteboard_camera/set_roi std_msgs/msg/Float32MultiArray "{data: $data}" > /dev/null \
    && echo "region sent: $data  (rejected regions are reported in output/node.log)"
