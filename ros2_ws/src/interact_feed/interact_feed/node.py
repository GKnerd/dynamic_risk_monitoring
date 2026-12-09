import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .prediction import (BODY_POINTS, INTERACT_JOINTS, NECK, STEPS, TORSO, TRACKER_FRAMES, mean_future, spread,
                         to_message, transform_matrix)

FRAME = "base"

# Stickman of the mean at the last step
EDGES = (("head", "chest"), ("chest", "pelvis"),
         ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("left_wrist", "left_hand"),
         ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("right_wrist", "right_hand"))

LIFETIME = Duration(sec=0, nanosec=200_000_000)

# Spheres at 0.33, 0.67 and 1 s ahead, opacity from near to far
SPHERE_STEPS = (4, 9, 14)
SPHERE_ALPHA = (0.15, 0.10, 0.06)


class InteractFeed(Node):
    """
    The InterACT prediction as a Gaussian future of the 11 body points in `base`: mean from mean_future, spread
    sigma_j k / 15 at step k with sigma_j from the parameters sigma_m.<point>.

    Topics:
        in:  /interact/model_input              27 floats; the Neck of the latest one is the Neck now
        in:  /interact/prediction_trajectory    405 floats, (15, 9, 3) in `seyond`
        in:  /tf, /tf_static                    seyond -> base and the head, chest and pelvis trackers
        out: /interact_feed/prediction          660 floats, (step 15, point 11, value 4), value = x, y, z, sigma
        out: /interact_feed/uncertainty         mean path per point, spheres of radius sphere_sigmas * sigma at
                                                0.33, 0.67 and 1 s, stickman at the last step
    """

    def __init__(self) -> None:
        super().__init__("interact_feed")
        for name in BODY_POINTS:
            self.declare_parameter(f"sigma_m.{name}", Parameter.Type.DOUBLE)
        self.sigma = spread([self.get_parameter(f"sigma_m.{name}").value for name in BODY_POINTS])
        self.sphere_sigmas = self.declare_parameter("sphere_sigmas", 1.0).value

        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.neck_now    = None

        self.create_subscription(Float32MultiArray, "/interact/model_input", self._on_input, 10)
        self.create_subscription(Float32MultiArray, "/interact/prediction_trajectory", self._on_prediction, 10)
        self.prediction_pub  = self.create_publisher(Float32MultiArray, "/interact_feed/prediction", 10)
        self.uncertainty_pub = self.create_publisher(MarkerArray, "/interact_feed/uncertainty", 10)

    def _on_input(self, msg: Float32MultiArray) -> None:
        self.neck_now = np.array(msg.data[3 * NECK:3 * NECK + 3])

    def _on_prediction(self, msg: Float32MultiArray) -> None:
        if self.neck_now is None:
            self.get_logger().warn("Skipping a prediction, no model input yet", throttle_duration_sec=2.0)
            return
        if len(msg.data) != STEPS * INTERACT_JOINTS * 3:
            self.get_logger().warn(f"Skipping a prediction of {len(msg.data)} floats "
                                   f"(expected {STEPS * INTERACT_JOINTS * 3})", throttle_duration_sec=2.0)
            return
        try:
            base_from_seyond = transform_matrix(self.tf_buffer.lookup_transform(FRAME, "seyond", Time()).transform)
            torso_now = np.array([transform_matrix(self.tf_buffer.lookup_transform(
                FRAME, TRACKER_FRAMES[name], Time()).transform)[:3, 3] for name in TORSO])
        except TransformException as ex:
            self.get_logger().warn(f"Skipping a prediction, missing TF: {ex}", throttle_duration_sec=2.0)
            return

        prediction = np.array(msg.data).reshape(STEPS, INTERACT_JOINTS, 3)
        mean = mean_future(prediction, self.neck_now, torso_now, base_from_seyond)
        self.prediction_pub.publish(to_message(mean, self.sigma))
        self.uncertainty_pub.publish(self._markers(mean))

    def _markers(self, mean) -> MarkerArray:
        """The mean path per point, spheres at SPHERE_STEPS, more opaque near now; the stickman at the last step."""
        stamp   = self.get_clock().now().to_msg()
        markers = MarkerArray()
        path = self._marker("path", 0, Marker.LINE_LIST, stamp)
        path.scale.x = 0.01
        path.color.r, path.color.g, path.color.b, path.color.a = 1.0, 0.5, 0.0, 0.8
        path.points = [Point(x=p[0], y=p[1], z=p[2]) for j in range(len(BODY_POINTS))
                       for k in range(STEPS - 1) for p in (mean[k, j], mean[k + 1, j])]
        markers.markers.append(path)

        for i, (k, alpha) in enumerate(zip(SPHERE_STEPS, SPHERE_ALPHA)):
            for j in range(len(BODY_POINTS)):
                marker = self._marker("spread", i * len(BODY_POINTS) + j, Marker.SPHERE, stamp)
                marker.pose.position = Point(x=mean[k, j, 0], y=mean[k, j, 1], z=mean[k, j, 2])
                marker.scale.x = marker.scale.y = marker.scale.z = 2.0 * self.sphere_sigmas * self.sigma[k, j]
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.5, 0.0, alpha
                markers.markers.append(marker)

        skeleton = self._marker("skeleton", 0, Marker.LINE_LIST, stamp)
        skeleton.scale.x = 0.02
        skeleton.color.r, skeleton.color.g, skeleton.color.b, skeleton.color.a = 0.0, 0.8, 1.0, 1.0
        skeleton.points = [Point(x=p[0], y=p[1], z=p[2]) for edge in EDGES
                           for p in (mean[-1, BODY_POINTS.index(name)] for name in edge)]
        markers.markers.append(skeleton)
        return markers

    @staticmethod
    def _marker(ns: str, marker_id: int, marker_type: int, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id    = FRAME
        marker.header.stamp       = stamp
        marker.ns                 = ns
        marker.id                 = marker_id
        marker.type               = marker_type
        marker.action             = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.lifetime           = LIFETIME
        return marker


def main(args=None) -> None:
    rclpy.init(args=args)
    node = InteractFeed()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
