"""Draw ground-truth boxes, coordinate axes and CAD wireframes on RGB images."""
import cv2
import numpy as np

from . import cad, geometry

CLASS_COLORS = {"l_bracket": (0, 255, 200), "flanged_collar": (255, 90, 220),
                "t_slot_block": (255, 170, 0), "hex_nut": (120, 255, 40)}
AXIS_COLORS = ((235, 40, 40), (40, 200, 40), (50, 90, 255))
_SHIFT = 4


def _line(image, start, end, color, thickness):
    p, q = (np.round(np.array([start, end]) * (1 << _SHIFT))).astype(int).tolist()
    cv2.line(image, p, q, color, thickness, cv2.LINE_AA, _SHIFT)


def draw_wireframe(image, label, K, depth, color=None, thickness=1):
    """Draw the sharp CAD edges of one object that are not hidden.

    depth is the noise-free scene depth, used to remove hidden line segments.
    color defaults to the class color.
    """
    part = cad.load_part(label.name)
    camera = geometry.transform_points(label.T_cam_obj, part.vertices)
    # Nearest-surface tolerance: the farthest depth in each 3x3 neighborhood.
    limit = cv2.dilate(depth, np.ones((3, 3), np.uint8)) + 0.002
    height, width = depth.shape
    for a, b in part.feature_edges():
        points = camera[a] + np.linspace(0, 1, 40)[:, None] * (camera[b] - camera[a])
        uv = geometry.project_points(points, K)
        u, v = np.round(uv).astype(int).T
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        seen = np.zeros(len(points), bool)
        seen[inside] = points[inside, 2] <= limit[v[inside], u[inside]]
        for i in np.nonzero(seen[:-1] & seen[1:])[0]:
            _line(image, uv[i], uv[i + 1], color or CLASS_COLORS[label.name], thickness)


def draw_axes(image, label, K, colors=AXIS_COLORS, thickness=2):
    """Draw the object frame: x red, y green, z blue."""
    length = 0.4 * cad.load_part(label.name).diameter
    points = np.vstack([np.zeros(3), length * np.eye(3)])
    uv = geometry.project_points(points, K, label.T_cam_obj)
    for end, color in zip(uv[1:], colors):
        _line(image, uv[0], end, color, thickness)


def draw_bbox(image, label, taken, text=None):
    """Draw the 2D box with a caption, by default part name and visibility.

    taken holds the rectangles of earlier captions and is extended.
    """
    x1, y1, x2, y2 = label.bbox
    color = CLASS_COLORS[label.name]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
    text = text or f"{label.name} {100 * label.visibility:.0f}%"
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    (width, height), _ = cv2.getTextSize(text, font, scale, 1)
    width, height = width + 4, height + 7
    left = int(np.clip(x1, 0, image.shape[1] - width))
    right = int(np.clip(x2 - width, 0, image.shape[1] - width))
    above = [(x, y1 - k * height) for k in (1, 2) for x in (left, right)]
    spots = above + [(left, y2 + 1), (right, y2 + 1),
                     *((left, y1 - k * height) for k in range(3, 6))]

    def free(x, y):
        return 0 <= y <= image.shape[0] - height and all(
            x + width < a or x > c or y + height < b or y > d for a, b, c, d in taken)

    x, y = next((spot for spot in spots if free(*spot)), spots[0])
    taken.append((x, y, x + width, y + height))
    cv2.rectangle(image, (x, y), (x + width, y + height), (20, 20, 20), -1)
    cv2.putText(image, text, (x + 2, y + height - 4), font, scale, color, 1, cv2.LINE_AA)


def draw_labels(frame):
    """Copy of the frame's RGB image with all ground truth drawn."""
    image = frame.rgb.copy()
    for label in frame.objects:
        draw_wireframe(image, label, frame.K, frame.depth_clean)
    for label in frame.objects:
        draw_axes(image, label, frame.K)
    taken = []
    for label in frame.objects:
        draw_bbox(image, label, taken)
    return image
