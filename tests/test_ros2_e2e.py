"""Run the ROS 2 nodes end to end with scripts/verify_ros2_e2e.py."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_ros2_e2e import unavailable  # noqa: E402


@pytest.mark.skipif(unavailable() is not None, reason=str(unavailable()))
def test_ros2_nodes_end_to_end(tmp_path):
    # Its own session, so that an overrunning run can be stopped as a whole. The
    # script stops the launch it started when it is interrupted.
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "verify_ros2_e2e.py"),
         "--output-dir", str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=600)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
    assert process.returncode == 0, output[-4000:]
    metrics = json.loads((tmp_path / "ros2_e2e_metrics.json").read_text())
    assert all(metrics["checks"].values())
    assert metrics["scenes"] == 5
    assert metrics["tf_transforms_verified"] == metrics["poses_received"] > 0
    assert (tmp_path / "ros2_e2e_preview.png").is_file()
