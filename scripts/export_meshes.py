"""Regenerate the mesh assets in assets/meshes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pose6d import cad  # noqa: E402

cad.export_meshes()
for name in cad.PART_NAMES:
    part = cad.load_part(name)
    print(f"{name}: {len(part.vertices)} vertices, {len(part.triangles)} triangles, "
          f"{len(part.collision_paths)} collision pieces, "
          f"diameter {part.diameter * 1000:.1f} mm")
