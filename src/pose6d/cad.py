"""Procedural industrial parts, their mesh assets and reference CAD data.

All dimensions are in meters. Each part frame is centered on the axis-aligned
bounding box of the part.

Symmetry groups (rotations that map the part onto itself):
    l_bracket      C1 (none): the upright spans only part of the width.
    flanged_collar C1 (none): keyway in the bore and a flat on the flange.
    t_slot_block   C1 (none): offset stem and a notch at one end.
    hex_nut        D6 (12 rotations): 60 degree steps about z, each optionally
                   combined with a 180 degree flip about x. Use ADD-S.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from . import meshing

MESH_DIR = Path(__file__).resolve().parents[2] / "assets" / "meshes"


def _circle(radius, angles, center=(0.0, 0.0)):
    return np.stack([center[0] + radius * np.cos(angles),
                     center[1] + radius * np.sin(angles)], axis=1)


def _l_bracket():
    """L-bracket: base plate with a round hole and a partial-width upright."""
    side = np.linspace(0.0, 0.028, 5)
    hx, hy = 0.040, 0.020
    xs = sorted({0.0, 0.012, *np.round(hx + side, 6), 0.080})
    ys = sorted({0.0, 0.012, *np.round(hy + side, 6), 0.056})

    def in_hole_square(i, j):
        return hx <= xs[i] < hx + 0.028 - 1e-6 and hy <= ys[j] < hy + 0.028 - 1e-6

    cells = meshing.box_cells(xs, ys, [0.0, 0.012],
                              lambda i, j, k: not in_hole_square(i, j))
    cells += meshing.box_cells(xs, ys, [0.012, 0.050],
                               lambda i, j, k: ys[j] < 0.012 - 1e-6 and xs[i] < 0.054)

    # Perimeter of the hole square, counter-clockwise from the lower left.
    s = side[:-1]
    perimeter = np.concatenate([
        np.stack([hx + s, np.full(4, hy)], 1),
        np.stack([np.full(4, hx + 0.028), hy + s], 1),
        np.stack([hx + 0.028 - s, np.full(4, hy + 0.028)], 1),
        np.stack([np.full(4, hx), hy + 0.028 - s], 1)])
    center = (hx + 0.014, hy + 0.014)
    angles = np.arctan2(perimeter[:, 1] - center[1], perimeter[:, 0] - center[0])
    cells += meshing.ring_cells([_circle(0.009, angles, center), perimeter], 0.0, 0.012)
    return cells


def _flanged_collar():
    """Stepped bushing with a bore keyway and a flat on the flange."""
    n = 32
    angles = 2 * np.pi * (np.arange(n) - 1) / n
    flange = np.minimum(0.036, 0.029 / np.maximum(-np.cos(angles), 1e-9))
    outline = np.stack([flange * np.cos(angles), flange * np.sin(angles)], 1)
    loops = [_circle(0.013, angles), _circle(0.0185, angles),
             _circle(0.024, angles), outline]

    def not_keyway(ring, sector):
        return not (ring == 0 and sector < 2)

    cells = meshing.ring_cells(loops, 0.0, 0.012, not_keyway)
    cells += meshing.ring_cells(loops[:3], 0.012, 0.046, not_keyway)
    return cells


def _t_slot_block():
    """T-shaped machined block with an off-center stem and an end notch."""
    xs = [0.0, 0.022, 0.066, 0.084]
    ys = [0.0, 0.010, 0.028, 0.048]
    zs = [0.0, 0.016, 0.040]

    def occupied(i, j, k):
        if k == 0:
            return not (i == 2 and j == 2)  # notch in the flange corner
        return j == 1 and i < 2  # stem, shorter than the flange

    return meshing.box_cells(xs, ys, zs, occupied)


def _hex_nut():
    """Hexagonal nut with a round bore."""
    n = 24
    angles = 2 * np.pi * np.arange(n) / n
    sector = np.mod(angles, np.pi / 3) - np.pi / 6
    hexagon = 0.026 / np.cos(sector)
    outer = np.stack([hexagon * np.cos(angles), hexagon * np.sin(angles)], 1)
    return meshing.ring_cells([_circle(0.0145, angles), outer], 0.0, 0.022)


def _rotation(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = c
    r[i, j], r[j, i] = -s, s
    return r


_BUILDERS = {
    "l_bracket": _l_bracket,
    "flanged_collar": _flanged_collar,
    "t_slot_block": _t_slot_block,
    "hex_nut": _hex_nut,
}
PART_NAMES = tuple(_BUILDERS)
CLASS_IDS = {name: i + 1 for i, name in enumerate(PART_NAMES)}


def symmetries(name):
    """Rotation matrices of the part's symmetry group, identity first."""
    if name != "hex_nut":
        return [np.eye(3)]
    return [_rotation(2, k * np.pi / 3) @ flip
            for flip in (np.eye(3), _rotation(0, np.pi))
            for k in range(6)]


def build_cells(name):
    """Hexahedral cells of a part, centered on its bounding box."""
    cells = _BUILDERS[name]()
    points = np.concatenate(cells)
    center = 0.5 * (points.min(0) + points.max(0))
    return [c - center for c in cells]


def export_meshes(mesh_dir=MESH_DIR):
    """Write the surface mesh and convex collision pieces of every part."""
    mesh_dir = Path(mesh_dir)
    (mesh_dir / "collision").mkdir(parents=True, exist_ok=True)
    for name in PART_NAMES:
        cells = build_cells(name)
        meshing.write_stl(mesh_dir / f"{name}.stl", *meshing.surface_mesh(cells))
        for old in (mesh_dir / "collision").glob(f"{name}_*.stl"):
            old.unlink()
        for i, piece in enumerate(meshing.convex_pieces(cells)):
            meshing.write_stl(mesh_dir / "collision" / f"{name}_{i:03d}.stl",
                              *meshing.hull_mesh(piece))


@dataclass(frozen=True)
class Part:
    """Reference CAD data of one part, loaded from its mesh files."""

    name: str
    class_id: int
    mesh_path: Path
    collision_paths: tuple
    vertices: np.ndarray
    triangles: np.ndarray
    diameter: float

    def sample_surface(self, count=2000, seed=0):
        """Area-uniform surface points and their outward normals."""
        rng = np.random.default_rng(seed)
        normals, areas = meshing.face_normals(self.vertices, self.triangles)
        index = rng.choice(len(areas), size=count, p=areas / areas.sum())
        r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
        weights = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
        points = np.einsum("ni,nij->nj", weights, self.vertices[self.triangles[index]])
        return points, normals[index]

    def feature_edges(self, angle_deg=20.0):
        """Vertex index pairs of sharp edges, for wireframe drawing."""
        normals, _ = meshing.face_normals(self.vertices, self.triangles)
        owners = {}
        for f, tri in enumerate(self.triangles):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                owners.setdefault(tuple(sorted((int(tri[a]), int(tri[b])))), []).append(f)
        limit = np.cos(np.radians(angle_deg))
        return np.array([edge for edge, faces in owners.items()
                         if normals[faces[0]] @ normals[faces[1]] < limit])


@lru_cache(maxsize=None)
def load_part(name):
    """Load a part from the exported mesh assets."""
    path = MESH_DIR / f"{name}.stl"
    vertices, triangles = meshing.read_stl(path)
    extremes = vertices[ConvexHull(vertices).vertices]
    pieces = tuple(sorted((MESH_DIR / "collision").glob(f"{name}_*.stl")))
    return Part(name, CLASS_IDS[name], path, pieces, vertices, triangles,
                float(pdist(extremes).max()))
