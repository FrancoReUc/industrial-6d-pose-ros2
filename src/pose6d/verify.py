"""Check ground-truth poses against the rendered images."""
import numpy as np

from . import cad, geometry


def iou(a, b):
    """Intersection over union of two boolean masks."""
    return float((a & b).sum() / max((a | b).sum(), 1))


def alignment(frame, label, T_cam_obj=None):
    """Compare the CAD rasterized at a pose with the renderer output.

    Returns (silhouette IoU against the object rendered alone, median absolute
    depth error in meters on its visible pixels). Pass T_cam_obj to evaluate a
    pose other than the ground truth.
    """
    part = cad.load_part(label.name)
    T = label.T_cam_obj if T_cam_obj is None else T_cam_obj
    silhouette, depth = geometry.rasterize(part.vertices, part.triangles, frame.K, T,
                                           frame.mask.shape)
    visible = (frame.mask == label.instance_id) & silhouette
    error = np.median(np.abs(depth[visible] - frame.depth_clean[visible]))
    return iou(silhouette, frame.amodal_masks[label.instance_id]), float(error)
