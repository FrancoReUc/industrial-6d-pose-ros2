"""Tests for the CAD parts, the scene generator and its ground truth."""
import itertools

import mujoco
import numpy as np
import pytest
from scipy.ndimage import binary_dilation
from scipy.spatial import ConvexHull, cKDTree

from pose6d import cad, generator, geometry, meshing, scene, verify

SEEDS = (3, 7, 11, 21)


@pytest.fixture(scope="module")
def frames():
    return [generator.generate_frame(seed) for seed in SEEDS]


def labeled(frames):
    return [(frame, label) for frame in frames for label in frame.objects]


def signed_volume(vertices, triangles):
    a, b, c = np.moveaxis(vertices[triangles], 1, 0)
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def same_point_set(a, b, tolerance=1e-6):
    return (cKDTree(a).query(b)[0].max() < tolerance
            and cKDTree(b).query(a)[0].max() < tolerance)


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_mesh_is_watertight_and_outward(name):
    part = cad.load_part(name)
    edges = [(int(t[i]), int(t[(i + 1) % 3])) for t in part.triangles for i in range(3)]
    assert len(set(edges)) == len(edges)
    assert all((b, a) in set(edges) for a, b in edges)
    assert signed_volume(part.vertices, part.triangles) > 0


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_collision_pieces_tile_the_part(name):
    part = cad.load_part(name)
    volumes = [ConvexHull(meshing.read_stl(p)[0]).volume for p in part.collision_paths]
    assert sum(volumes) == pytest.approx(
        signed_volume(part.vertices, part.triangles), rel=1e-4)


def test_mesh_assets_are_up_to_date(tmp_path):
    cad.export_meshes(tmp_path)
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.stl"))
    assert written == sorted(p.relative_to(cad.MESH_DIR) for p in cad.MESH_DIR.rglob("*.stl"))
    for path in written:
        new, _ = meshing.read_stl(tmp_path / path)
        old, _ = meshing.read_stl(cad.MESH_DIR / path)
        assert same_point_set(new, old), path


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_mujoco_mesh_matches_cad(name):
    instance = scene.Instance(name, True, "object1", "visual1", 1)
    model = scene.build_model([instance], {})
    mesh = model.mesh(name).id
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.mesh_quat[mesh])
    T = geometry.pose_matrix(rotation.reshape(3, 3), model.mesh_pos[mesh])
    vertices = geometry.transform_points(T, model.mesh_vert[start:start + count])

    # The geom frame must compose with the mesh frame to the CAD frame.
    geom = model.geom("visual1")
    mujoco.mju_quat2Mat(rotation, geom.quat)
    G = geometry.pose_matrix(rotation.reshape(3, 3), geom.pos)
    in_body = geometry.transform_points(
        G, model.mesh_vert[start:start + count].astype(float))
    assert same_point_set(vertices, cad.load_part(name).vertices)
    assert same_point_set(in_body, cad.load_part(name).vertices)


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_surface_samples_and_diameter(name):
    part = cad.load_part(name)
    points, normals = part.sample_surface(3000, seed=1)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert np.all(points >= part.vertices.min(0) - 1e-9)
    assert np.all(points <= part.vertices.max(0) + 1e-9)
    assert np.array_equal(points, part.sample_surface(3000, seed=1)[0])
    extent = np.ptp(part.vertices, axis=0)
    assert extent.max() <= part.diameter <= np.linalg.norm(extent) + 1e-9


@pytest.mark.parametrize("name", cad.PART_NAMES)
def test_symmetry_groups(name):
    vertices = cad.load_part(name).vertices
    declared = cad.symmetries(name)
    assert len(declared) == (12 if name == "hex_nut" else 1)
    for rotation in declared:
        assert np.linalg.det(rotation) == pytest.approx(1)
        assert same_point_set(vertices, vertices @ rotation.T)
    # No undeclared symmetry among the axis-aligned rotations.
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            rotation = np.eye(3)[list(axes)] * signs
            if np.linalg.det(rotation) < 0:
                continue
            if same_point_set(vertices, vertices @ rotation.T):
                assert any(np.allclose(rotation, s) for s in declared)


def test_projection_round_trip():
    rng = np.random.default_rng(0)
    K = geometry.intrinsics(scene.FOVY, scene.WIDTH, scene.HEIGHT)
    pixels = rng.uniform((0, 0), (scene.WIDTH - 1, scene.HEIGHT - 1), (500, 2))
    depth = rng.uniform(0.2, 1.5, 500)
    points = geometry.backproject(pixels, depth, K)
    assert np.allclose(points[:, 2], depth)
    assert np.abs(geometry.project_points(points, K) - pixels).max() < 0.5


def test_ground_truth_aligns_with_render(frames):
    for frame, label in labeled(frames):
        score, depth_error = verify.alignment(frame, label)
        assert score > 0.995, (frame.seed, label.name)
        assert depth_error < 1e-5, (frame.seed, label.name)


def test_projected_surface_points_fall_on_the_silhouette(frames):
    for frame, label in labeled(frames):
        points, _ = cad.load_part(label.name).sample_surface(5000)
        uv = np.round(geometry.project_points(points, frame.K, label.T_cam_obj)).astype(int)
        uv = uv[((uv >= 0) & (uv < (scene.WIDTH, scene.HEIGHT))).all(1)]
        silhouette = binary_dilation(frame.amodal_masks[label.instance_id])
        assert silhouette[uv[:, 1], uv[:, 0]].mean() > 0.999


def test_alignment_detects_small_errors(frames):
    """A 2 mm pose error or a half pixel camera error must lower the score."""
    truth, moved, shifted = [], [], []
    for frame, label in labeled(frames):
        truth.append(verify.alignment(frame, label)[0])
        T = label.T_cam_obj.copy()
        T[0, 3] += 0.002
        moved.append(verify.alignment(frame, label, T)[0])
        part = cad.load_part(label.name)
        K = frame.K.copy()
        K[0, 2] += 0.5
        silhouette, _ = geometry.rasterize(part.vertices, part.triangles, K,
                                           label.T_cam_obj, frame.mask.shape)
        shifted.append(verify.iou(silhouette, frame.amodal_masks[label.instance_id]))
    assert all(m < t - 0.01 for m, t in zip(moved, truth))
    assert all(s < t for s, t in zip(shifted, truth))


def test_labels_are_consistent_with_masks(frames):
    for frame, label in labeled(frames):
        visible = frame.mask == label.instance_id
        rows, cols = np.nonzero(visible)
        assert label.bbox == [cols.min(), rows.min(), cols.max(), rows.max()]
        assert label.visible_pixels == visible.sum() >= generator.MIN_VISIBLE_PIXELS
        assert generator.MIN_VISIBILITY <= label.visibility <= 1
        assert label.visibility + label.occlusion == pytest.approx(1)
        assert 0 <= label.truncation <= 1
        assert (visible & ~frame.amodal_masks[label.instance_id]).sum() == 0
        R = label.T_cam_obj[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
        assert label.T_cam_obj[2, 3] > 0


def test_hidden_and_tiny_objects_are_filtered():
    instance = scene.Instance("hex_nut", True, "object1", "visual1", 1)
    amodal = np.zeros((scene.HEIGHT, scene.WIDTH), bool)
    amodal[100:200, 100:200] = True
    for visible_rows in (0, 5):  # fully hidden, then 5 percent visible
        mask = np.zeros_like(amodal, dtype=np.uint8)
        mask[100:100 + visible_rows, 100:200] = 1
        assert generator._label(instance, mask, amodal, None, None, None) is None


def test_depth_is_valid(frames):
    for frame in frames:
        assert frame.depth.dtype == np.float32 and frame.depth.shape == (480, 640)
        assert frame.rgb.shape == (480, 640, 3) and frame.rgb.dtype == np.uint8
        assert np.isfinite(frame.depth).all() and (frame.depth_clean > 0).all()
        valid = frame.depth > 0
        assert 0.001 < 1 - valid.mean() < 0.2
        assert np.median(np.abs(frame.depth - frame.depth_clean)[valid]) < 0.004


def test_objects_rest_inside_the_tray():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        instances, sizes = generator._sample_instances(rng)
        model = scene.build_model(instances, sizes)
        data, kept = scene.settle(model, instances, rng)
        assert 2 <= sum(i.is_target for i in kept) <= 4
        for instance in kept:
            assert np.abs(data.body(instance.body).xpos[:2]).max() <= scene.TRAY_HALF
        assert np.abs(data.qvel).max() < 0.5


def test_seeds_give_diverse_scenes(frames):
    for a, b in itertools.combinations(frames, 2):
        assert not np.allclose(a.T_world_cam, b.T_world_cam, atol=1e-3)
        assert not np.allclose(a.lighting["key"]["direction"],
                               b.lighting["key"]["direction"], atol=1e-3)
        assert not np.array_equal(a.mask, b.mask)


def test_same_seed_gives_identical_frame(frames):
    first, again = frames[0], generator.generate_frame(SEEDS[0])
    for field in ("rgb", "depth", "mask", "K", "T_world_cam"):
        assert np.array_equal(getattr(first, field), getattr(again, field)), field
    assert len(first.objects) == len(again.objects)
    for a, b in zip(first.objects, again.objects):
        assert (a.name, a.bbox, a.visibility) == (b.name, b.bbox, b.visibility)
        assert np.array_equal(a.T_cam_obj, b.T_cam_obj)


def test_save_frame(frames, tmp_path):
    generator.save_frame(frames[0], tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "rgb.png", "mask.png", "depth.npy", "labels.json"}
