"""Estimate the 6D pose of the parts in synchronized RGB-D images.

Parameters:
    onnx_path        detector model; empty for outputs/onnx/detector.onnx
    score_threshold  detector operating threshold
    provider         tensorrt, cuda or cpu; empty tries them in this order
    deterministic    one Open3D thread per part, so that results repeat

Every output of a frame carries the stamp of its images. /pose6d/detections is a
JSON string whose classes, scores and tf_frames are in the order of the poses of
/pose6d/poses; it also reports the detector provider and the estimator time.
Images arriving while a frame is being processed are queued one deep, so only
the newest is kept.
"""
import dataclasses
import json
import time

import message_filters
import numpy as np
import open3d as o3d
from geometry_msgs.msg import PoseArray, TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import MarkerArray

from pose6d import backends
from pose6d.pose_estimator import ROOT, Config, PoseEstimator

from . import common, visualization

PROVIDERS = {"": None, "tensorrt": backends.TRT, "cuda": backends.CUDA, "cpu": backends.CPU}


class Pose6D(Node):
    def __init__(self):
        super().__init__("pose6d_node")
        defaults = Config()
        onnx_path = self.declare_parameter("onnx_path", "").value
        threshold = self.declare_parameter("score_threshold", defaults.score_threshold).value
        provider = self.declare_parameter("provider", "").value
        deterministic = self.declare_parameter("deterministic", defaults.deterministic).value
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {sorted(PROVIDERS)}, got {provider!r}")
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        self.estimator = PoseEstimator(
            dataclasses.replace(defaults, score_threshold=threshold, deterministic=deterministic),
            detector_path=onnx_path or ROOT / "outputs" / "onnx" / "detector.onnx",
            session_provider=PROVIDERS[provider])

        self._poses = self.create_publisher(PoseArray, common.POSES_TOPIC, common.latched(10))
        self._markers = self.create_publisher(MarkerArray, common.MARKERS_TOPIC,
                                              common.latched(10))
        self._debug = self.create_publisher(Image, common.DEBUG_TOPIC, common.latched(10))
        self._detections = self.create_publisher(String, common.DETECTIONS_TOPIC,
                                                 common.latched(10))
        self._tf = TransformBroadcaster(self)

        # Subscribe last: the scene publisher waits for this before it starts.
        subscribers = [message_filters.Subscriber(self, kind, topic,
                                                  qos_profile=common.latched(1))
                       for kind, topic in ((Image, common.RGB_TOPIC),
                                           (Image, common.DEPTH_TOPIC),
                                           (CameraInfo, common.INFO_TOPIC))]
        self._sync = message_filters.TimeSynchronizer(subscribers, 5)
        self._sync.registerCallback(self._process)
        self.get_logger().info(f"ready, detector on {self.estimator.provider}")

    def _process(self, rgb_msg, depth_msg, info_msg):
        rgb = common.image_to_numpy(rgb_msg)
        depth = common.image_to_numpy(depth_msg)
        K = np.array(info_msg.k, float).reshape(3, 3)
        header = rgb_msg.header

        start = time.perf_counter()
        results, _ = self.estimator.estimate(rgb, depth, K)
        compute_ms = 1000 * (time.perf_counter() - start)
        results = [r for r in results if r.T_cam_obj is not None]

        poses = PoseArray(header=header,
                          poses=[visualization.pose_message(r.T_cam_obj) for r in results])
        frames = [f"{r.name}_{i}" for i, r in enumerate(results)]
        transforms = []
        for child, pose in zip(frames, poses.poses):
            transform = TransformStamped(header=header, child_frame_id=child)
            t = transform.transform.translation
            t.x, t.y, t.z = pose.position.x, pose.position.y, pose.position.z
            transform.transform.rotation = pose.orientation
            transforms.append(transform)
        if transforms:
            self._tf.sendTransform(transforms)
        self._detections.publish(String(data=json.dumps({
            "stamp_ns": header.stamp.sec * 10**9 + header.stamp.nanosec,
            "classes": [r.name for r in results], "scores": [r.score for r in results],
            "tf_frames": frames, "provider": self.estimator.provider,
            "compute_ms": compute_ms})))
        self._poses.publish(poses)
        self._markers.publish(visualization.markers(header, results))
        self._debug.publish(common.numpy_to_image(
            visualization.debug_image(rgb, K, results), "rgb8", header))
        self.get_logger().info(f"{len(results)} poses in {compute_ms / 1000:.2f} s")


def main(args=None):
    common.run_node(Pose6D, args)


if __name__ == "__main__":
    main()
