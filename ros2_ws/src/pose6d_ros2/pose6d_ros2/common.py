"""Topic names, QoS, image conversion and node startup shared by both nodes.

cv_bridge is not used: the Jazzy build does not import with NumPy 2.
"""
import array
import signal

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

FRAME_ID = "camera_optical_frame"
RGB_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/depth/image_rect_raw"
INFO_TOPIC = "/camera/color/camera_info"
SCENE_TOPIC = "/scene/info"
POSES_TOPIC = "/pose6d/poses"
MARKERS_TOPIC = "/pose6d/markers"
DEBUG_TOPIC = "/pose6d/debug_image"
DETECTIONS_TOPIC = "/pose6d/detections"

_ENCODINGS = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "32FC1": (np.float32, 1)}


def latched(depth):
    """Reliable, transient local QoS: late subscribers get the last messages."""
    return QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)


def image_to_numpy(msg):
    """rgb8 or bgr8 as an RGB uint8 array, 32FC1 as a float32 array."""
    if msg.encoding not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    dtype, channels = _ENCODINGS[msg.encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    rows = np.frombuffer(msg.data, dtype).reshape(msg.height, msg.step // dtype.itemsize)
    image = rows[:, :msg.width * channels].astype(dtype.newbyteorder("="))
    if channels == 1:
        return image
    image = image.reshape(msg.height, msg.width, channels)
    return image[..., ::-1].copy() if msg.encoding == "bgr8" else image


def numpy_to_image(image, encoding, header):
    dtype, _ = _ENCODINGS[encoding]
    image = np.ascontiguousarray(image, dtype)
    msg = Image(header=header, height=image.shape[0], width=image.shape[1],
                encoding=encoding, is_bigendian=0, step=image.strides[0])
    msg.data = array.array("B", image.tobytes())
    return msg


def run_node(factory, args=None):
    """Create a node, spin it and shut down quietly on SIGINT or SIGTERM."""
    rclpy.init(args=args)
    node = None
    try:
        node = factory()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A callback interrupted by shutdown fails when it tries to publish.
        if rclpy.ok():
            raise
    finally:
        # Ctrl+C reaches a launched node twice, from the terminal and forwarded
        # by ros2 launch. The second one must not interrupt the clean up.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
