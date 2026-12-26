"""Markers and debug image built from pose estimates only."""
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import Point, Pose
from scipy.spatial.transform import Rotation
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from pose6d import cad, geometry, overlay


def pose_message(T):
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = (float(v) for v in T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = (
        float(v) for v in q)
    return msg


def _color(rgb):
    r, g, b = (v / 255 for v in rgb)
    return ColorRGBA(r=r, g=g, b=b, a=1.0)


def _points(array):
    return [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in array]


def markers(header, results):
    """A clearing marker, then wireframe, axes and label of every estimate."""
    array = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for index, result in enumerate(results):
        part = cad.load_part(result.name)
        pose = pose_message(result.T_cam_obj)
        color = _color(overlay.CLASS_COLORS[result.name])

        def marker(namespace, kind):
            item = Marker(header=header, ns=namespace, id=index, type=kind, action=Marker.ADD,
                          color=color)
            array.markers.append(item)
            return item

        wireframe = marker("wireframe", Marker.LINE_LIST)
        wireframe.pose = pose
        wireframe.scale.x = 0.0012
        wireframe.points = _points(part.vertices[part.feature_edges()].reshape(-1, 3))

        axes = marker("axes", Marker.LINE_LIST)
        axes.pose = pose
        axes.scale.x = 0.0025
        for end, axis_color in zip(0.4 * part.diameter * np.eye(3), overlay.AXIS_COLORS):
            axes.points += _points([np.zeros(3), end])
            axes.colors += [_color(axis_color)] * 2

        label = marker("label", Marker.TEXT_VIEW_FACING)
        label.pose.position.x = pose.position.x
        # Above the part in the image: the optical frame has y pointing down.
        label.pose.position.y = pose.position.y - 0.6 * part.diameter
        label.pose.position.z = pose.position.z
        label.scale.z = 0.014
        label.text = f"{result.name} {result.score:.2f}"
    return array


def debug_image(rgb, K, results):
    """RGB with the CAD wireframe, axes and caption of every estimate.

    Only the edges a part hides itself are removed, so that no depth is needed
    and pose errors stay visible.
    """
    image = np.ascontiguousarray(rgb).copy()
    posed = []
    for result in results:
        part = cad.load_part(result.name)
        _, depth = geometry.rasterize(part.vertices, part.triangles, K, result.T_cam_obj,
                                      image.shape[:2])
        depth = np.where(np.isfinite(depth), depth, 10.0).astype(np.float32)
        label = SimpleNamespace(name=result.name, T_cam_obj=result.T_cam_obj)
        overlay.draw_wireframe(image, label, K, depth, (20, 20, 20), 3)
        overlay.draw_wireframe(image, label, K, depth, thickness=1)
        posed.append(label)
    for label in posed:
        overlay.draw_axes(image, label, K)
    taken = []
    for result in results:
        x1, y1, x2, y2 = np.round(result.box).astype(int).tolist()
        label = SimpleNamespace(name=result.name, bbox=[x1, y1, x2, y2])
        overlay.draw_bbox(image, label, taken, f"{result.name} {result.score:.2f}")
    return image
