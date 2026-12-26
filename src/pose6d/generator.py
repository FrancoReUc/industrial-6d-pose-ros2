"""Seeded generation of RGB-D frames with 6D pose ground truth."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from . import cad, geometry, noise, randomize, scene  # noqa: E402

MIN_VISIBLE_PIXELS = 80
MIN_VISIBILITY = 0.15


@dataclass
class ObjectLabel:
    """Ground truth of one visible target part.

    bbox is [u_min, v_min, u_max, v_max], inclusive pixel indices of the visible
    mask. visibility is visible pixels divided by the pixels of the same object
    rendered alone (both inside the image); occlusion is 1 - visibility.
    truncation is the fraction of surface points projecting outside the image.
    T_cam_obj maps object points into the OpenCV camera frame.
    """

    name: str
    class_id: int
    instance_id: int
    bbox: list
    visible_pixels: int
    visibility: float
    occlusion: float
    truncation: float
    T_cam_obj: np.ndarray


@dataclass
class Frame:
    """One rendered scene. depth has sensor noise; depth_clean does not."""

    seed: int
    rgb: np.ndarray
    depth: np.ndarray
    depth_clean: np.ndarray
    mask: np.ndarray
    amodal_masks: dict
    K: np.ndarray
    T_world_cam: np.ndarray
    lighting: dict
    objects: list


def _sample_instances(rng):
    names = rng.choice(cad.PART_NAMES, size=rng.integers(2, 5), replace=False)
    instances, sizes = [], {}
    for name in names:
        k = len(instances) + 1
        instances.append(scene.Instance(str(name), True, f"object{k}", f"visual{k}", k))
    for _ in range(rng.integers(1, 3)):
        k = len(instances) + 1
        kind = str(rng.choice(scene.DISTRACTOR_KINDS))
        r = rng.uniform(0.012, 0.022)
        sizes[f"object{k}"] = {"box": [r, r * rng.uniform(0.6, 1.8), r * rng.uniform(0.5, 1.0)],
                               "cylinder": [r * 0.8, r * rng.uniform(0.7, 1.6)],
                               "sphere": [r * 0.85]}[kind]
        instances.append(scene.Instance(kind, False, f"object{k}", f"visual{k}", k))
    return instances, sizes


def _instance_mask(renderer, model, data, instances):
    """uint8 image with instance ids, 0 for background."""
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="cam")
    ids, types = np.moveaxis(renderer.render(), -1, 0)
    renderer.disable_segmentation_rendering()
    mask = np.zeros(ids.shape, np.uint8)
    for instance in instances:
        geom = (ids == model.geom(instance.geom).id) & (types == mujoco.mjtObj.mjOBJ_GEOM)
        mask[geom] = instance.instance_id
    return mask


def _amodal_mask(renderer, model, data, instance):
    """Silhouette of one object with every other geom hidden."""
    groups = model.geom_group.copy()
    target = model.geom(instance.geom).id
    model.geom_group[:] = 4
    model.geom_group[target] = groups[target]
    mask = _instance_mask(renderer, model, data, [instance]) > 0
    model.geom_group[:] = groups
    return mask


def _label(instance, mask, amodal, data, T_world_cam, K):
    visible = mask == instance.instance_id
    count = int(visible.sum())
    visibility = count / max(int(amodal.sum()), 1)
    if count < MIN_VISIBLE_PIXELS or visibility < MIN_VISIBILITY:
        return None
    body = data.body(instance.body)
    T_world_obj = geometry.pose_matrix(body.xmat.reshape(3, 3), body.xpos)
    T_cam_obj = geometry.invert_pose(T_world_cam) @ T_world_obj
    points, _ = cad.load_part(instance.name).sample_surface(1000)
    uv = geometry.project_points(points, K, T_cam_obj)
    outside = ((uv < -0.5) | (uv > np.array(mask.shape[::-1]) - 0.5)).any(1)
    rows, cols = np.nonzero(visible)
    return ObjectLabel(
        instance.name, cad.CLASS_IDS[instance.name], instance.instance_id,
        [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
        count, float(visibility), float(1 - visibility), float(outside.mean()), T_cam_obj)


def generate_frame(seed):
    """Build, settle, randomize and render the scene defined by seed."""
    rng = np.random.default_rng(seed)
    instances, sizes = _sample_instances(rng)
    model = scene.build_model(instances, sizes)
    data, instances = scene.settle(model, instances, rng)

    randomize.randomize_appearance(model, instances, rng)
    lighting = randomize.randomize_lighting(model, rng)
    T_world_cam = randomize.sample_camera(rng)
    camera = model.camera("cam").id
    model.cam_pos[camera] = T_world_cam[:3, 3]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (T_world_cam[:3, :3] @ geometry.MUJOCO_TO_OPENCV).ravel())
    model.cam_quat[camera] = quat
    mujoco.mj_forward(model, data)
    K = geometry.intrinsics(scene.FOVY, scene.WIDTH, scene.HEIGHT)

    model.vis.quality.offsamples = 4
    with mujoco.Renderer(model, scene.HEIGHT, scene.WIDTH) as renderer:
        renderer.update_scene(data, camera="cam")
        rgb = renderer.render().copy()
    # Depth and ids must not be multisampled: blended ids mislabel edge pixels.
    model.vis.quality.offsamples = 0
    with mujoco.Renderer(model, scene.HEIGHT, scene.WIDTH) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="cam")
        depth = renderer.render().astype(np.float32)
        renderer.disable_depth_rendering()
        mask = _instance_mask(renderer, model, data, instances)
        targets = [i for i in instances if i.is_target]
        amodal = {i.instance_id: _amodal_mask(renderer, model, data, i) for i in targets}

    labels = [_label(i, mask, amodal[i.instance_id], data, T_world_cam, K) for i in targets]
    return Frame(seed, noise.noisy_rgb(rgb, rng), noise.noisy_depth(depth, rng), depth, mask,
                 amodal, K, T_world_cam, lighting, [o for o in labels if o is not None])


def save_frame(frame, directory):
    """Write rgb.png, mask.png, depth.npy and labels.json."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.rgb).save(directory / "rgb.png")
    Image.fromarray(frame.mask).save(directory / "mask.png")
    np.save(directory / "depth.npy", frame.depth)
    labels = {
        "seed": frame.seed,
        "K": frame.K.tolist(),
        "T_world_cam": frame.T_world_cam.tolist(),
        "objects": [{**vars(o), "T_cam_obj": o.T_cam_obj.tolist()} for o in frame.objects],
    }
    (directory / "labels.json").write_text(json.dumps(labels, indent=2))
