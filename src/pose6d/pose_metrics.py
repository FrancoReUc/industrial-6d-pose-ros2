"""6D pose error metrics: ADD, ADD-S and translation and rotation errors."""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import cad, geometry


@lru_cache(maxsize=None)
def model_points(name, count=2000):
    """Surface points of a part used for ADD and ADD-S."""
    return cad.load_part(name).sample_surface(count, seed=1)[0]


def add_error(points, T_est, T_gt):
    """Mean distance between corresponding model points under the two poses."""
    difference = geometry.transform_points(T_est, points) - geometry.transform_points(T_gt, points)
    return float(np.linalg.norm(difference, axis=1).mean())


def adds_error(points, T_est, T_gt):
    """Mean distance from each ground-truth point to the nearest estimated point."""
    tree = cKDTree(geometry.transform_points(T_est, points))
    distances, _ = tree.query(geometry.transform_points(T_gt, points))
    return float(distances.mean())


def rotation_error(R_est, R_gt, symmetries=(np.eye(3),)):
    """Geodesic angle in degrees to the closest symmetric ground-truth rotation."""
    traces = [np.trace(R_est.T @ R_gt @ S) for S in symmetries]
    return float(np.degrees(np.arccos(np.clip((max(traces) - 1) / 2, -1, 1))))


def pose_errors(name, T_est, T_gt):
    """All errors of one estimate. add_s_metric is ADD-S for symmetric parts.

    add_s_metric ("ADD(-S)") is ADD for asymmetric parts and ADD-S for the hex
    nut. Distances are in meters, rotation in degrees.
    """
    points = model_points(name)
    symmetries = cad.symmetries(name)
    add, adds = add_error(points, T_est, T_gt), adds_error(points, T_est, T_gt)
    return {"add": add, "adds": adds, "add_s_metric": adds if len(symmetries) > 1 else add,
            "translation_m": float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3])),
            "rotation_deg": rotation_error(T_est[:3, :3], T_gt[:3, :3], symmetries)}


def passes(name, error, fraction):
    """True if a distance error is below the given fraction of the part diameter."""
    return bool(error < fraction * cad.load_part(name).diameter)
