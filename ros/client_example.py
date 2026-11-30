"""How another module asks the camera for the ink on the board.

Copy the `detect_ink` function into the erase routine. It needs only rclpy and
std_srvs, not this repository.

Usage (camera node running):  python ros/client_example.py
"""
import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from std_srvs.srv import Trigger


def detect_ink(node: Node, client, timeout_s: float = 5.0) -> dict:
    """Call the camera and return its answer.

    Move the arm to the photo pose and let it come to rest before calling.
    Returns e.g. {"ink_present": True, "boxes": [[x_min, y_min, x_max, y_max], ...],
    "regions": [[x_mm, y_mm, r_mm], ...],
    "unobserved_fraction": 0.0, ...}. Raises RuntimeError if the camera could
    not inspect the board (no image, markers hidden).
    """
    if not client.wait_for_service(timeout_sec=timeout_s):
        raise RuntimeError("camera service not available: is ros/camera.py running?")
    future = client.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
    if future.result() is None:
        raise RuntimeError("camera service did not answer in time")
    answer = json.loads(future.result().message)
    if not future.result().success:
        raise RuntimeError(f"camera could not inspect the board: {answer['error']}")
    return answer


def set_region(publisher, x_min: float, y_min: float, x_max: float, y_max: float) -> None:
    """Tell the camera to inspect only this rectangle (whiteboard millimetres).

    ``publisher = node.create_publisher(Float32MultiArray, "/whiteboard_camera/set_roi", 10)``.
    A polygon works too: publish [x1, y1, x2, y2, ...]. Empty data clears the
    region. The next detect_ink() answer contains "roi", the region really used.
    """
    publisher.publish(Float32MultiArray(data=[float(x_min), float(y_min), float(x_max), float(y_max)]))


def main():
    rclpy.init()
    node = Node("camera_client_example")
    client = node.create_client(Trigger, "/whiteboard_camera/detect")
    try:
        answer = detect_ink(node, client)
        if answer.get("roi"):
            xs, ys = [p[0] for p in answer["roi"]], [p[1] for p in answer["roi"]]
            print(f"inspected region: x {min(xs):.0f} to {max(xs):.0f} mm, y {min(ys):.0f} to {max(ys):.0f} mm")
        else:
            print("inspected region: whole drawing area")
        print("ink present:", answer["ink_present"])
        for x0, y0, x1, y1 in answer.get("boxes", []):
            # One rectangle per group of ink: wipe it with parallel passes.
            print(f"  wipe box x {x0:.1f} to {x1:.1f} mm, y {y0:.1f} to {y1:.1f} mm  ({x1 - x0:.0f} x {y1 - y0:.0f} mm)")
        for x, y, r in answer["regions"]:
            # The eraser must cover a circle of radius r around (x, y).
            print(f"  erase around x={x:.1f} mm  y={y:.1f} mm  ink radius={r:.1f} mm")
        if answer["unobserved_fraction"] > 0.05:
            print(f"  note: {100 * answer['unobserved_fraction']:.0f} % of the board could not be checked")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
