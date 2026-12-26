"""Publish synthetic RGB-D tray scenes as camera topics.

Parameters:
    seeds            scene seeds, in publication order
    period           seconds between scenes; keep it above the estimator time
    loop             start over after the last seed
    min_subscribers  wait for this many RGB subscribers before the first scene

The three camera messages of a scene share one stamp. /scene/info carries the
seed of that stamp as JSON, so that results can be related to a scene. The
camera topics are transient local: a late subscriber gets the current scene
without it being published, and processed, a second time.
"""
import json
import time

from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header, String

from pose6d.generator import generate_frame

from . import common


class ScenePublisher(Node):
    def __init__(self):
        super().__init__("scene_publisher_node")
        self.seeds = list(self.declare_parameter("seeds", list(range(20000, 20005))).value)
        self.period = self.declare_parameter("period", 8.0).value
        self.loop = self.declare_parameter("loop", True).value
        self.min_subscribers = self.declare_parameter("min_subscribers", 1).value
        self._rgb = self.create_publisher(Image, common.RGB_TOPIC, common.latched(1))
        self._depth = self.create_publisher(Image, common.DEPTH_TOPIC, common.latched(1))
        self._info = self.create_publisher(CameraInfo, common.INFO_TOPIC, common.latched(1))
        self._scene = self.create_publisher(String, common.SCENE_TOPIC, common.latched(100))
        self._frames = {}
        self._count = 0
        self._last = None
        self.create_timer(0.2, self._tick)

    def _frame(self, seed):
        if seed not in self._frames:
            self._frames[seed] = generate_frame(seed)
        return self._frames[seed]

    def _tick(self):
        if not self.seeds or (not self.loop and self._count >= len(self.seeds)):
            return
        if self._last is None and self._rgb.get_subscription_count() < self.min_subscribers:
            return
        if self._last is not None and time.monotonic() - self._last < self.period:
            return
        seed = self.seeds[self._count % len(self.seeds)]
        frame = self._frame(seed)
        self._last = time.monotonic()
        self._count += 1
        self._publish(frame)

    def _publish(self, frame):
        stamp = self.get_clock().now().to_msg()
        header = Header(stamp=stamp, frame_id=common.FRAME_ID)
        height, width = frame.depth.shape
        info = CameraInfo(header=header, height=height, width=width,
                          distortion_model="plumb_bob", d=[0.0] * 5)
        info.k = frame.K.ravel().astype(float)
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(v) for row in frame.K for v in (*row, 0.0)]
        self._scene.publish(String(data=json.dumps(
            {"seed": frame.seed, "stamp_ns": stamp.sec * 10**9 + stamp.nanosec})))
        self._info.publish(info)
        self._depth.publish(common.numpy_to_image(frame.depth, "32FC1", header))
        self._rgb.publish(common.numpy_to_image(frame.rgb, "rgb8", header))
        self.get_logger().info(f"published scene seed {frame.seed}")


def main(args=None):
    common.run_node(ScenePublisher, args)


if __name__ == "__main__":
    main()
