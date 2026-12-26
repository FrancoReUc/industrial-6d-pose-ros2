"""ROS 2 nodes around the pose6d library of this repository.

The library is not copied into the package. Sourcing the workspace puts the
repository src directory on PYTHONPATH. If it is still not importable, for
example with a merged install, it is taken from POSE6D_ROOT or from a parent
directory of this file.
"""
import importlib.util
import os
import sys
from pathlib import Path


def _add_library():
    if importlib.util.find_spec("pose6d") is not None:
        return
    roots = [Path(os.environ["POSE6D_ROOT"])] if "POSE6D_ROOT" in os.environ else []
    for root in [*roots, *Path(__file__).resolve().parents]:
        if (root / "src" / "pose6d" / "__init__.py").is_file():
            sys.path.append(str(root / "src"))
            return


_add_library()
