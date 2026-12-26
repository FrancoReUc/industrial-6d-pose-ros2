"""Build watertight part meshes from conforming hexahedral cells.

A part is a list of cells, each an (8, 3) array ordered as the bottom quad
(counter-clockwise seen from +z) followed by the top quad. Neighboring cells
share complete faces, so the part surface is the set of faces used only once.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

# Outward-facing quads of a cell.
_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
          (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def prism(quad_xy, z0, z1):
    """Cell extruded from a counter-clockwise quad in the xy plane."""
    return np.array([(x, y, z) for z in (z0, z1) for x, y in quad_xy], dtype=float)


def box_cells(xs, ys, zs, occupied):
    """Cells of a rectilinear grid for which occupied(i, j, k) is true."""
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                if occupied(i, j, k):
                    quad = [(xs[i], ys[j]), (xs[i + 1], ys[j]),
                            (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
                    cells.append(prism(quad, zs[k], zs[k + 1]))
    return cells


def ring_cells(loops, z0, z1, keep=lambda ring, sector: True):
    """Cells between consecutive closed loops, ordered from inner to outer.

    All loops have the same number of points, ordered counter-clockwise.
    """
    cells = []
    for r, (inner, outer) in enumerate(zip(loops[:-1], loops[1:])):
        n = len(inner)
        for s in range(n):
            t = (s + 1) % n
            if keep(r, s):
                cells.append(prism([inner[s], outer[s], outer[t], inner[t]], z0, z1))
    return cells


def surface_mesh(cells):
    """Weld cell vertices and return the boundary as (vertices, triangles)."""
    points = np.concatenate(cells)
    _, first, inverse = np.unique(np.round(points, 7), axis=0,
                                  return_index=True, return_inverse=True)
    vertices = points[first]
    ids = inverse.reshape(-1, 8)

    faces = {}
    for cell in ids:
        for face in _FACES:
            quad = [int(cell[i]) for i in face]
            key = tuple(sorted(quad))
            if key in faces:
                del faces[key]
            else:
                faces[key] = quad

    triangles = np.array([t for a, b, c, d in faces.values()
                          for t in ((a, b, c), (a, c, d))])
    used, triangles = np.unique(triangles, return_inverse=True)
    return vertices[used], triangles.reshape(-1, 3)


def convex_pieces(cells):
    """Greedily merge cells whose union is exactly convex.

    Returns one point array per piece. The pieces tile the part exactly, so
    their convex hulls can be used as collision geometry.
    """
    pieces = [(np.round(c, 7), ConvexHull(c).volume) for c in cells]
    merged = True
    while merged:
        merged = False
        i = 0
        while i < len(pieces):
            j = i + 1
            while j < len(pieces):
                a, b = pieces[i], pieces[j]
                shared = (a[0][:, None] == b[0][None]).all(-1).any(1).sum()
                if shared >= 4:
                    union = np.unique(np.concatenate([a[0], b[0]]), axis=0)
                    volume = ConvexHull(union).volume
                    if volume <= (a[1] + b[1]) * (1 + 1e-5):
                        pieces[i] = (union, volume)
                        del pieces[j]
                        merged = True
                        continue
                j += 1
            i += 1
    return [p for p, _ in pieces]


def hull_mesh(points):
    """Convex hull of points as (vertices, outward triangles)."""
    hull = ConvexHull(points)
    triangles = hull.simplices.copy()
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    triangles[flip] = triangles[flip][:, ::-1]
    used, triangles = np.unique(triangles, return_inverse=True)
    return points[used], triangles.reshape(-1, 3)


def face_normals(vertices, triangles):
    """Unit normals and areas of all triangles."""
    corners = vertices[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return cross / length[:, None], 0.5 * length


_STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)),
                        ("attr", "<u2")])


def write_stl(path, vertices, triangles):
    """Write a binary STL file."""
    records = np.zeros(len(triangles), dtype=_STL_RECORD)
    records["normal"] = face_normals(vertices, triangles)[0]
    records["corners"] = vertices[triangles]
    with Path(path).open("wb") as f:
        f.write(b"\0" * 80)
        f.write(np.uint32(len(triangles)).tobytes())
        f.write(records.tobytes())


def read_stl(path):
    """Read a binary STL file as welded (vertices, triangles)."""
    records = np.frombuffer(Path(path).read_bytes(), dtype=_STL_RECORD, offset=84)
    corners = records["corners"].reshape(-1, 3)
    vertices, inverse = np.unique(corners, axis=0, return_inverse=True)
    return vertices.astype(float), inverse.reshape(-1, 3)
