"""6D pose estimation from predicted 2D boxes, noisy depth and intrinsics.

For every detected box the estimator
  1. removes the tray plane, fitted to the whole depth image with RANSAC,
  2. isolates the part cluster (statistical outlier removal and DBSCAN),
  3. generates global hypotheses from FPFH feature matching (several seeded
     RANSAC runs and one fast global registration),
  4. refines hypotheses with multi-scale point-to-plane ICP, and
  5. keeps the pose whose rendered CAD depth best explains the observed depth.

Nothing here reads ground truth. Registration runs from the scene cluster to the
CAD cloud, so that every source point has a counterpart on the model; the result
is inverted to T_cam_obj, which maps object points into the OpenCV camera frame.

All random steps are seeded. Each part is processed on one Open3D thread unless
Config.deterministic is False: multithreaded RANSAC does not repeat, and the
rounding noise of multithreaded ICP can flip nearly tied hypotheses.

The pose without refinement (`coarse`) and the pose refined from that single
coarse hypothesis (`single`) are returned as well, for the ablation.
"""
import contextlib
import ctypes
import itertools
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import open3d as o3d

from . import backends, cad, detector, geometry

ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = o3d.pipelines.registration


@dataclass(frozen=True)
class Config:
    """Tunable parameters. Lengths are in meters."""

    score_threshold: float = 0.46
    roi_margin: int = 4
    depth_min: float = 0.1
    depth_max: float = 1.5
    plane_threshold: float = 0.0025
    plane_clearance: float = 0.0035
    plane_stride: int = 4
    cluster_voxel: float = 0.002
    cluster_eps: float = 0.006
    cluster_min_points: int = 8
    outlier_neighbors: int = 20
    outlier_std: float = 2.0
    min_points: int = 40
    feature_voxel: float = 0.004
    normal_radius: float = 0.008
    fpfh_radii: tuple = (0.012, 0.020, 0.030)
    ransac_runs: int = 12
    ransac_iterations: int = 50000
    ransac_distance: float = 0.006
    mutual_filter: bool = False
    use_fgr: bool = True
    icp_distances: tuple = (0.010, 0.004, 0.002)
    icp_iterations: tuple = (30, 30, 30)
    refine_top: int = 12
    flip_top: int = 2
    flip_keep: int = 4
    render_stride: int = 2
    depth_tolerance: float = 0.004
    seed: int = 0
    deterministic: bool = True


class _GlobalControl(ctypes.Structure):
    """Memory layout of oneTBB's tbb::global_control."""

    _fields_ = [("value", ctypes.c_size_t), ("reserved", ctypes.c_ssize_t),
                ("parameter", ctypes.c_int)]


@lru_cache(maxsize=None)
def _tbb():
    """The oneTBB library bundled with Open3D, or None if it is not available."""
    try:
        library = ctypes.CDLL(str(Path(o3d.__file__).parent / "libtbb.so.12"))
        return (library._ZN3tbb6detail2r16createERNS0_2d114global_controlE,
                library._ZN3tbb6detail2r17destroyERNS0_2d114global_controlE)
    except (OSError, AttributeError):
        return None


@contextlib.contextmanager
def _single_thread(enabled):
    """Limit Open3D to one thread inside the block.

    Open3D has no Python setting for its thread count, so this uses the control
    object of the oneTBB library it ships with.
    """
    functions = _tbb() if enabled else None
    if functions is None:
        yield
        return
    create, destroy = functions
    control = _GlobalControl(1, 0, 0)  # max_allowed_parallelism = 1
    create(ctypes.byref(control))
    try:
        yield
    finally:
        destroy(ctypes.byref(control))


@dataclass
class PoseEstimate:
    """Result for one detection. Poses are None when no pose could be computed."""

    name: str
    class_id: int
    box: np.ndarray
    score: float
    T_cam_obj: np.ndarray = None
    fitness: float = 0.0
    inlier_rmse: float = 0.0
    verification: float = 0.0
    T_coarse: np.ndarray = None
    T_single: np.ndarray = None
    failure: str = ""
    scene_points: np.ndarray = None
    timing: dict = field(default_factory=dict)


@dataclass
class _Model:
    """Precomputed CAD data of one part."""

    cloud: o3d.geometry.PointCloud
    features: list
    dense: o3d.geometry.PointCloud
    rays: o3d.t.geometry.RaycastingScene
    vertices: np.ndarray
    flips: list


def _cloud(points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def _fpfh(cloud, radius):
    search = o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=100)
    return REGISTRATION.compute_fpfh_feature(cloud, search)


def _axis_rotations():
    """The 23 non-identity rotations that permute the coordinate axes."""
    rotations = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.eye(3)[list(order)] * signs
            if np.linalg.det(R) > 0 and not np.array_equal(R, np.eye(3)):
                rotations.append(geometry.pose_matrix(R, np.zeros(3)))
    return rotations


def _build_model(name, config):
    part = cad.load_part(name)
    points, normals = part.sample_surface(40000, config.seed)
    full = _cloud(points)
    full.normals = o3d.utility.Vector3dVector(normals)
    cloud = full.voxel_down_sample(config.feature_voxel)
    cloud.normalize_normals()
    dense = full.voxel_down_sample(config.cluster_voxel / 2)
    dense.normalize_normals()
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(part.vertices.astype(np.float32)),
                       o3d.core.Tensor(part.triangles.astype(np.uint32)))
    features = [_fpfh(cloud, radius) for radius in config.fpfh_radii]
    # Rotations about the part axes cover the typical ambiguities of prismatic
    # parts seen from one side.
    return _Model(cloud, features, dense, rays, part.vertices, _axis_rotations())


def fit_plane(depth, K, config=Config()):
    """Dominant plane of a depth image as (unit normal, offset).

    The normal points towards the camera, so normal @ p + offset is the height
    of point p above the plane. Returns None if there are too few points.
    """
    stride = config.plane_stride
    sampled = depth[::stride, ::stride]
    rows, cols = np.nonzero((sampled > config.depth_min) & (sampled < config.depth_max))
    if len(rows) < 100:
        return None
    pixels = np.stack([cols * stride, rows * stride], 1)
    points = geometry.backproject(pixels, sampled[rows, cols], K)
    normal, offset = _ransac_plane(points, config)
    return (normal, offset) if offset > 0 else (-normal, -offset)


def _ransac_plane(points, config, trials=300):
    """Seeded RANSAC plane with a least-squares refit on the inliers.

    Written in NumPy because Open3D's multithreaded plane segmentation does not
    repeat exactly for a fixed seed.
    """
    rng = np.random.default_rng(config.seed)
    a, b, c = np.moveaxis(points[rng.integers(len(points), size=(trials, 3))], 1, 0)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    offsets = -(normals * a).sum(1)
    probe = points[::max(len(points) // 4000, 1)]
    counts = (np.abs(probe @ normals.T + offsets) < config.plane_threshold).sum(0)
    best = np.argmax(counts)
    inliers = points[np.abs(points @ normals[best] + offsets[best]) < config.plane_threshold]
    center = inliers.mean(0)
    normal = np.linalg.svd(inliers - center, full_matrices=False)[2][2]
    return normal, -normal @ center


def roi_points(depth, K, box, config=Config()):
    """Camera-frame points and pixels of the valid depth inside a padded box."""
    height, width = depth.shape
    x1, y1 = np.maximum(np.floor(box[:2]) - config.roi_margin, 0).astype(int)
    x2 = min(int(np.ceil(box[2])) + config.roi_margin, width)
    y2 = min(int(np.ceil(box[3])) + config.roi_margin, height)
    crop = depth[y1:y2, x1:x2]
    rows, cols = np.nonzero((crop > config.depth_min) & (crop < config.depth_max))
    pixels = np.stack([cols + x1, rows + y1], 1)
    return geometry.backproject(pixels, crop[rows, cols], K), pixels


def segment(depth, K, box, plane, config=Config()):
    """Foreground points of the part inside a box, or an empty array.

    Points within plane_clearance of the tray plane are removed. Of the DBSCAN
    clusters of the rest, the one with most points near the box center is kept.
    """
    points, pixels = roi_points(depth, K, box, config)
    if plane is not None and len(points):
        points = points[points @ plane[0] + plane[1] > config.plane_clearance]
    if len(points) < config.min_points:
        return np.zeros((0, 3))
    cloud = _cloud(points).voxel_down_sample(config.cluster_voxel)
    if len(cloud.points) > config.outlier_neighbors:
        cloud, _ = cloud.remove_statistical_outlier(config.outlier_neighbors, config.outlier_std)
    labels = np.array(cloud.cluster_dbscan(config.cluster_eps, config.cluster_min_points))
    points = np.asarray(cloud.points)
    if not len(labels) or labels.max() < 0:
        return np.zeros((0, 3))
    center = 0.5 * (box[:2] + box[2:])
    half = np.maximum(0.5 * (box[2:] - box[:2]), 1.0)
    offset = (geometry.project_points(points, K) - center) / half
    weight = np.exp(-2.0 * (offset ** 2).sum(1))
    best = np.argmax(np.bincount(labels[labels >= 0], weight[labels >= 0]))
    return points[labels == best]


class _View:
    """Observed depth of one ROI, for scoring poses by rendering the CAD mesh."""

    def __init__(self, depth, K, box, points, plane, config):
        height, width = depth.shape
        stride = config.render_stride
        x1, y1 = np.maximum(np.floor(box[:2]) - 2 * config.roi_margin, 0).astype(int)
        x2 = min(int(np.ceil(box[2])) + 2 * config.roi_margin, width)
        y2 = min(int(np.ceil(box[3])) + 2 * config.roi_margin, height)
        u, v = np.meshgrid(np.arange(x1, x2, stride), np.arange(y1, y2, stride))
        self.observed = depth[v, u].ravel()
        pixels = np.stack([u.ravel(), v.ravel()], 1)
        self.directions = geometry.backproject(pixels, np.ones(len(pixels)), K)
        # Pixels of the segmented cluster, found by projecting its points.
        cluster = np.zeros(depth.shape, bool)
        cols, rows = np.round(geometry.project_points(points, K)).astype(int).T
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        cluster[rows[inside], cols[inside]] = True
        for axis in (0, 1):
            cluster |= np.roll(cluster, 1, axis) | np.roll(cluster, -1, axis)
        self.cluster = cluster[v, u].ravel() & (self.observed > 0)
        self.plane = plane
        self.tolerance = config.depth_tolerance

    def score(self, model, T):
        """Agreement in [0, 1] between the pose and the observed depth.

        explained / (explained + free-space violations + unexplained cluster
        pixels). Model surface behind a closer object counts neither way.
        """
        T_obj_cam = geometry.invert_pose(T)
        directions = self.directions @ T_obj_cam[:3, :3].T
        origins = np.broadcast_to(T_obj_cam[:3, 3], directions.shape)
        rays = np.hstack([origins, directions]).astype(np.float32)
        rendered = model.rays.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        hit = np.isfinite(rendered)
        valid = hit & (self.observed > 0)
        error = self.observed[valid] - rendered[valid]
        matched = np.zeros(len(hit), bool)
        matched[valid] = np.abs(error) < self.tolerance
        explained = matched.sum()
        violations = (error > self.tolerance).sum()
        unexplained = (self.cluster & ~matched).sum()
        score = explained / max(explained + violations + unexplained, 1)
        if self.plane is not None:
            height = geometry.transform_points(T, model.vertices) @ self.plane[0] + self.plane[1]
            # A resting part cannot reach below the tray floor.
            score -= 10.0 * max(-height.min() - 0.004, 0.0)
        return float(score)


class PoseEstimator:
    """Detector plus per-box point cloud registration.

    session_provider is one of the ONNX Runtime providers, or None to try
    TensorRT, CUDA and CPU in this order. detector_path=None skips loading the
    detector, for use with estimate_box only.
    """

    def __init__(self, config=Config(), detector_path=ROOT / "outputs" / "onnx" / "detector.onnx",
                 session_provider=None, cache=ROOT / ".cache" / "trt" / "pose"):
        self.config = config
        self.provider, self._run = None, None
        if detector_path is not None:
            self.provider, self._run = self._load_detector(detector_path, session_provider, cache)
        self.models = {name: _build_model(name, config) for name in cad.PART_NAMES}

    @staticmethod
    def _load_detector(path, provider, cache):
        wanted = [provider] if provider else [backends.TRT, backends.CUDA, backends.CPU]
        errors = []
        for candidate in wanted:
            try:
                session = backends.ort_session(path, candidate, cache)
                run = backends.ort_runner(session)
                run(np.zeros((1, 3, detector.HEIGHT, detector.WIDTH), np.float32))
                return candidate, run
            except Exception as error:  # provider libraries fail in several ways
                errors.append(f"{candidate}: {error}")
        raise RuntimeError("no execution provider works: " + "; ".join(errors))

    def detect(self, rgb):
        """Boxes, scores and class ids above the operating threshold."""
        heatmap, distances = self._run(detector.preprocess(rgb))
        return detector.decode(heatmap[0], distances[0], self.config.score_threshold)

    def estimate(self, rgb, depth, K):
        """Poses of all detected parts and the frame-level timing in ms."""
        start = time.perf_counter()
        detections = self.detect(rgb)
        detection_ms = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        plane = fit_plane(depth, K, self.config)
        plane_ms = 1000 * (time.perf_counter() - start)
        results = [self.estimate_box(depth, K, box, int(class_id), float(score), plane)
                   for box, score, class_id in zip(*detections)]
        return results, {"detection_ms": detection_ms, "plane_ms": plane_ms}

    def estimate_box(self, depth, K, box, class_id, score=1.0, plane=None):
        """Pose of the part of class class_id inside one predicted box."""
        with _single_thread(self.config.deterministic):
            return self._estimate_box(depth, K, box, class_id, score, plane)

    def _estimate_box(self, depth, K, box, class_id, score, plane):
        config = self.config
        name = cad.PART_NAMES[class_id - 1]
        box = np.asarray(box, float)
        result = PoseEstimate(name, class_id, box, score)

        start = time.perf_counter()
        points = segment(depth, K, box, plane, config)
        result.scene_points = points
        result.timing["segmentation_ms"] = 1000 * (time.perf_counter() - start)
        if len(points) < config.min_points:
            result.failure = "segmentation"
            return result

        start = time.perf_counter()
        model = self.models[name]
        view = _View(depth, K, box, points, plane, config)
        hypotheses = self._coarse(points, model)
        result.timing["global_ms"] = 1000 * (time.perf_counter() - start)
        if not hypotheses:
            result.failure = "global registration"
            return result
        scores = [view.score(model, T) for T in hypotheses]
        order = np.argsort(scores)[::-1]
        result.T_coarse = hypotheses[order[0]]
        result.timing["global_ms"] = 1000 * (time.perf_counter() - start)

        start = time.perf_counter()
        scene = _cloud(points)
        refined = [self._refine(scene, model, hypotheses[i]) for i in order[:config.refine_top]]
        result.T_single = refined[0][0]
        refined_scores = [view.score(model, r[0]) for r in refined]
        for candidate in self._flip_candidates(points, model, view, refined, refined_scores):
            refined.append(self._refine(scene, model, candidate))
            refined_scores.append(view.score(model, refined[-1][0]))
        best = int(np.argmax(refined_scores))
        result.T_cam_obj, result.fitness, result.inlier_rmse = refined[best]
        result.verification = refined_scores[best]
        result.timing["icp_ms"] = 1000 * (time.perf_counter() - start)
        return result

    def _coarse(self, points, model):
        """Global hypotheses T_cam_obj from FPFH correspondences."""
        config = self.config
        scene = _cloud(points)
        search = o3d.geometry.KDTreeSearchParamHybrid(radius=config.normal_radius, max_nn=30)
        scene.estimate_normals(search)
        scene.orient_normals_towards_camera_location(np.zeros(3))
        scene = scene.voxel_down_sample(config.feature_voxel)
        scene.normalize_normals()
        if len(scene.points) < 10:
            return []
        features = [_fpfh(scene, radius) for radius in config.fpfh_radii]
        distance = config.ransac_distance
        checkers = [REGISTRATION.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                    REGISTRATION.CorrespondenceCheckerBasedOnDistance(distance)]
        transforms = []
        for run in range(config.ransac_runs):
            # Runs cycle through the feature radii for more varied hypotheses.
            scale = run % len(features)
            o3d.utility.random.seed(config.seed + run)
            found = REGISTRATION.registration_ransac_based_on_feature_matching(
                scene, model.cloud, features[scale], model.features[scale], config.mutual_filter, distance,
                REGISTRATION.TransformationEstimationPointToPoint(False), 3, checkers,
                REGISTRATION.RANSACConvergenceCriteria(config.ransac_iterations, 0.999))
            if found.fitness > 0:
                transforms.append(np.asarray(found.transformation))
        if config.use_fgr:
            o3d.utility.random.seed(config.seed)
            option = REGISTRATION.FastGlobalRegistrationOption(
                maximum_correspondence_distance=distance)
            found = REGISTRATION.registration_fgr_based_on_feature_matching(
                scene, model.cloud, features[1 % len(features)],
                model.features[1 % len(features)], option)
            if found.fitness > 0:
                transforms.append(np.asarray(found.transformation))
        return [geometry.invert_pose(T) for T in transforms]

    def _flip_candidates(self, points, model, view, refined, scores):
        """Rotated variants of the best poses, screened with a quick coarse ICP."""
        config = self.config
        scene = _cloud(points).voxel_down_sample(config.feature_voxel)
        candidates = []
        for index in np.argsort(scores)[::-1][:config.flip_top]:
            for flip in model.flips:
                candidate = refine_icp(scene, model.cloud, refined[index][0] @ flip,
                                       config.icp_distances[:2], (15, 15))[0]
                candidates.append((view.score(model, candidate), len(candidates), candidate))
        return [c for _, _, c in sorted(candidates, reverse=True)[:config.flip_keep]]

    def _refine(self, scene, model, T_cam_obj):
        """Multi-scale point-to-plane ICP; returns (T_cam_obj, fitness, rmse)."""
        return refine_icp(scene, model.dense, T_cam_obj, self.config.icp_distances,
                          self.config.icp_iterations)


def refine_icp(scene, model, T_cam_obj, distances, iterations):
    """Point-to-plane ICP of a scene cloud onto a model cloud with normals.

    Takes and returns T_cam_obj. Fitness is the fraction of scene points with a
    model point within the last distance, rmse the error of those pairs.
    """
    T = geometry.invert_pose(T_cam_obj)
    for distance, count in zip(distances, iterations):
        found = REGISTRATION.registration_icp(
            scene, model, distance, T,
            REGISTRATION.TransformationEstimationPointToPlane(),
            REGISTRATION.ICPConvergenceCriteria(max_iteration=count))
        if found.fitness == 0:
            break
        T = np.array(found.transformation)
    final = REGISTRATION.evaluate_registration(scene, model, distances[-1], T)
    return geometry.invert_pose(T), float(final.fitness), float(final.inlier_rmse)
