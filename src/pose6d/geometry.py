"""Pinhole camera geometry in the OpenCV convention.

Camera frame: x right, y down, z forward. Integer pixel coordinates (u, v) are
pixel centers, so the principal point of a centered camera is ((W - 1) / 2,
(H - 1) / 2). A MuJoCo camera looks along its -z axis with y up, therefore
R_world_cv = R_world_mujoco @ diag(1, -1, -1).
"""
import numpy as np

MUJOCO_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def intrinsics(fovy_deg, width, height):
    """Intrinsic matrix K of a MuJoCo camera with vertical field of view fovy."""
    f = 0.5 * height / np.tan(0.5 * np.radians(fovy_deg))
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def pose_matrix(rotation, translation):
    """4x4 SE(3) matrix from a rotation matrix and a translation."""
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def invert_pose(T):
    """Inverse of an SE(3) matrix."""
    return pose_matrix(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def transform_points(T, points):
    """Apply an SE(3) matrix to (N, 3) points."""
    return points @ T[:3, :3].T + T[:3, 3]


def project_points(points, K, T=None):
    """Project (N, 3) points to (N, 2) pixels; T maps them into the camera."""
    if T is not None:
        points = transform_points(T, points)
    uvw = points @ K.T
    return uvw[:, :2] / uvw[:, 2:]


def backproject(pixels, depth, K):
    """Camera-frame points of (N, 2) pixels with (N,) z-depths."""
    homogeneous = np.column_stack([pixels, np.ones(len(pixels))])
    return homogeneous @ np.linalg.inv(K).T * np.asarray(depth)[:, None]


def rasterize(vertices, triangles, K, T, shape):
    """Silhouette and z-depth of a mesh, sampled at pixel centers.

    Independent of the renderer, so it can verify ground-truth poses. All
    vertices must lie in front of the camera. Depth is inf outside the mesh.
    """
    height, width = shape
    camera = transform_points(T, vertices)
    pixels = project_points(camera, K)
    depth = np.full(shape, np.inf)
    for tri in triangles:
        p, z = pixels[tri], camera[tri, 2]
        lo = np.maximum(np.ceil(p.min(0)), 0).astype(int)
        hi = np.minimum(np.floor(p.max(0)), [width - 1, height - 1]).astype(int)
        edge1, edge2 = p[1] - p[0], p[2] - p[0]
        area = edge1[0] * edge2[1] - edge1[1] * edge2[0]
        if np.any(hi < lo) or abs(area) < 1e-12:
            continue
        u, v = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        du, dv = u - p[0, 0], v - p[0, 1]
        b1 = (du * edge2[1] - dv * edge2[0]) / area
        b2 = (dv * edge1[0] - du * edge1[1]) / area
        inside = (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9)
        inverse_z = (1 - b1 - b2) / z[0] + b1 / z[1] + b2 / z[2]
        np.minimum.at(depth, (v[inside], u[inside]), 1.0 / inverse_z[inside])
    return np.isfinite(depth), depth
