"""Tests of the pose metrics, the depth segmentation and the registration."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose6d import backends, cad, geometry, pose_estimator, pose_metrics
from pose6d.generator import generate_frame

K = geometry.intrinsics(45.0, 640, 480)


def pose(rotvec=(0, 0, 0), translation=(0, 0, 0.4)):
    return geometry.pose_matrix(Rotation.from_rotvec(rotvec).as_matrix(), translation)


def test_add_of_a_pure_translation_is_its_length():
    points = pose_metrics.model_points("l_bracket")
    truth = pose((0.3, -0.2, 0.5))
    estimate = truth.copy()
    estimate[:3, 3] += (0.003, -0.004, 0.0)
    assert pose_metrics.add_error(points, estimate, truth) == pytest.approx(0.005)
    assert pose_metrics.adds_error(points, estimate, truth) <= 0.005 + 1e-9
    assert pose_metrics.add_error(points, truth, truth) == 0.0


def test_hex_nut_symmetries_do_not_count_as_error():
    truth = pose((0.4, 0.1, -0.7))
    for symmetry in cad.symmetries("hex_nut"):
        estimate = truth @ geometry.pose_matrix(symmetry, np.zeros(3))
        errors = pose_metrics.pose_errors("hex_nut", estimate, truth)
        assert errors["rotation_deg"] == pytest.approx(0.0, abs=1e-4)
        assert errors["add_s_metric"] == errors["adds"] < 0.002


def test_rotation_error_takes_the_closest_symmetric_rotation():
    truth = pose((0.4, 0.1, -0.7))
    turn = Rotation.from_euler("z", 65, degrees=True).as_matrix()
    estimate = truth[:3, :3] @ turn
    symmetric = pose_metrics.rotation_error(estimate, truth[:3, :3], cad.symmetries("hex_nut"))
    assert symmetric == pytest.approx(5.0, abs=1e-6)
    assert pose_metrics.rotation_error(estimate, truth[:3, :3]) == pytest.approx(65.0, abs=1e-6)


def test_asymmetric_part_uses_add_and_threshold_follows_the_diameter():
    truth = pose()
    flipped = truth @ pose((0, 0, np.pi), (0, 0, 0))
    errors = pose_metrics.pose_errors("t_slot_block", flipped, truth)
    assert errors["add_s_metric"] == errors["add"] > errors["adds"]
    limit = 0.1 * cad.load_part("t_slot_block").diameter
    assert pose_metrics.passes("t_slot_block", 0.99 * limit, 0.1)
    assert not pose_metrics.passes("t_slot_block", 1.01 * limit, 0.1)


def tray_depth():
    """Fronto-parallel floor at 0.5 m with a 60 x 60 pixel block 30 mm above it."""
    depth = np.full((480, 640), 0.5, np.float32)
    depth[200:260, 300:360] = 0.47
    depth[205:215, 305:315] = 0.0
    return depth


def test_backprojection_ignores_invalid_depth():
    points, pixels = pose_estimator.roi_points(tray_depth(), K, np.array([300, 200, 360, 260]))
    assert (points[:, 2] > 0).all()
    np.testing.assert_allclose(geometry.project_points(points, K), pixels, atol=1e-9)
    assert not ((pixels >= (305, 205)) & (pixels < (315, 215))).all(1).any()


def test_plane_is_removed_and_the_part_cluster_kept():
    depth = tray_depth()
    plane = pose_estimator.fit_plane(depth, K)
    np.testing.assert_allclose(plane[0], (0, 0, -1), atol=1e-3)
    assert plane[1] == pytest.approx(0.5, abs=1e-3)
    points = pose_estimator.segment(depth, K, np.array([295.0, 195.0, 365.0, 265.0]), plane)
    assert len(points) > 200
    np.testing.assert_allclose(points[:, 2], 0.47, atol=1e-3)


def test_segmentation_of_bare_floor_is_empty():
    depth = np.full((480, 640), 0.5, np.float32)
    plane = pose_estimator.fit_plane(depth, K)
    box = np.array([100.0, 100.0, 200.0, 200.0])
    assert len(pose_estimator.segment(depth, K, box, plane)) == 0


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_icp_recovers_a_known_transform(name):
    points, normals = cad.load_part(name).sample_surface(8000, seed=3)
    truth = pose((0.5, -0.8, 0.3), (0.02, -0.01, 0.4))
    camera = geometry.transform_points(truth, points)
    # Only the side facing the camera is observed.
    visible = ((normals @ truth[:3, :3].T) * camera).sum(1) < 0
    model = pose_estimator._build_model(name, pose_estimator.Config()).dense
    start = pose((0.06, -0.05, 0.04), (0.004, -0.003, 0.005))
    initial = truth.copy()
    initial[:3, :3] = start[:3, :3] @ truth[:3, :3]
    initial[:3, 3] += (0.004, -0.003, 0.005)
    estimate, fitness, rmse = pose_estimator.refine_icp(
        pose_estimator._cloud(camera[visible]), model, initial, (0.012, 0.004, 0.002),
        (50, 50, 50))
    errors = pose_metrics.pose_errors(name, estimate, truth)
    assert errors["translation_m"] < 0.001
    assert errors["rotation_deg"] < 1.0
    assert fitness > 0.95 and rmse < 0.001


def test_single_frame_end_to_end():
    config = pose_estimator.Config(ransac_runs=6)
    estimator = pose_estimator.PoseEstimator(config, session_provider=backends.CPU)
    frame = generate_frame(10000)
    results, timing = estimator.estimate(frame.rgb, frame.depth, frame.K)
    assert timing["detection_ms"] > 0
    truths = {o.name: o.T_cam_obj for o in frame.objects}
    posed = [r for r in results if r.name in truths and r.T_cam_obj is not None]
    assert len(posed) >= 2
    for result in posed:
        R = result.T_cam_obj[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)
        assert 0 < result.fitness <= 1
        assert result.T_coarse is not None and result.T_single is not None
        assert set(result.timing) == {"segmentation_ms", "global_ms", "icp_ms"}
    errors = [pose_metrics.pose_errors(r.name, r.T_cam_obj, truths[r.name]) for r in posed]
    assert sum(e["translation_m"] < 0.01 for e in errors) >= 2

    again, _ = estimator.estimate(frame.rgb, frame.depth, frame.K)
    for first, second in zip(results, again):
        if first.T_cam_obj is not None:
            np.testing.assert_allclose(first.T_coarse, second.T_coarse, atol=1e-6)
            np.testing.assert_allclose(first.T_cam_obj, second.T_cam_obj, atol=1e-6)
