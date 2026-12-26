"""End-to-end check of the ROS 2 nodes on held-out test scenes.

Builds the workspace, starts both nodes with the launch file and checks what a
subscriber receives: poses, TF transforms, markers, debug images and the pose
accuracy against the ground truth of the scene with the same stamp. Writes
ros2_e2e_metrics.json and ros2_e2e_preview.png and exits non-zero if a check
fails. It sources scripts/env.sh, ROS 2 and the workspace itself.

    python scripts/verify_ros2_e2e.py
"""
import argparse
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "ros2_ws"
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
PREPARED = "POSE6D_E2E_PREPARED"
MIN_PASS_RATE = 0.75
PERIOD = 8.0


def unavailable():
    """Why the check cannot run here, or None."""
    if not ROS_SETUP.is_file():
        return f"ROS 2 Jazzy is not installed ({ROS_SETUP} is missing)"
    if shutil.which("colcon") is None:
        return "colcon is not installed"
    return None


def prepare():
    """Build the workspace and restart this script with everything sourced."""
    env_sh, ros = shlex.quote(str(ROOT / "scripts" / "env.sh")), shlex.quote(str(ROS_SETUP))
    command = (f"source {env_sh} && source {ros} && cd {shlex.quote(str(WORKSPACE))} && "
               "colcon build --symlink-install && source install/setup.bash && "
               f"export {PREPARED}=1 && exec "
               + shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]))
    os.execvp("bash", ["bash", "-c", command])


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def group_alive(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def stop(process):
    """Stop the process group of the launch. Returns True if nothing is left."""
    for signum, grace in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if not group_alive(process.pid):
            break
        os.killpg(process.pid, signum)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and group_alive(process.pid):
            process.poll()
            time.sleep(0.1)
    process.poll()
    return not group_alive(process.pid)


def collect(seeds, timeout):
    """Run the nodes and gather, per stamp, everything a subscriber receives."""
    import rclpy
    from geometry_msgs.msg import PoseArray
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener
    from visualization_msgs.msg import MarkerArray

    from pose6d_ros2 import common

    frames, scenes, latency, transforms = {}, {}, {}, {}
    # Signals stay with Python, so that the finally block below always runs.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("pose6d_verifier")
    buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=600))
    listener = TransformListener(buffer, node)

    def store(key, stamp, value):
        frames.setdefault(stamp, {})[key] = value

    def on_scene(msg):
        data = json.loads(msg.data)
        scenes[data["stamp_ns"]] = data["seed"]

    def on_poses(msg):
        stamp = stamp_ns(msg.header.stamp)
        latency[stamp] = (node.get_clock().now().nanoseconds - stamp) / 1e6
        store("poses", stamp, msg)

    def on_detections(msg):
        data = json.loads(msg.data)
        store("detections", data["stamp_ns"], data)

    qos = common.latched(50)
    node.create_subscription(String, common.SCENE_TOPIC, on_scene, qos)
    node.create_subscription(PoseArray, common.POSES_TOPIC, on_poses, qos)
    node.create_subscription(String, common.DETECTIONS_TOPIC, on_detections, qos)
    node.create_subscription(
        MarkerArray, common.MARKERS_TOPIC,
        lambda m: store("markers", stamp_ns(m.markers[0].header.stamp), m), qos)
    node.create_subscription(
        Image, common.DEBUG_TOPIC,
        lambda m: store("debug", stamp_ns(m.header.stamp), m), qos)

    def complete():
        done = [s for s in scenes if len(frames.get(s, {})) == 4]
        return len(done) == len(seeds)

    process = None
    clean = True
    try:
        process = subprocess.Popen(
            ["ros2", "launch", "pose6d_ros2", "pose6d_demo.launch.py", "loop:=false",
             f"period:={PERIOD}", f"seeds:={list(seeds)}", f"python:={sys.executable}"],
            start_new_session=True)
        deadline = time.monotonic() + timeout
        while not complete() and time.monotonic() < deadline and process.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        for stamp, frame in frames.items():
            for child in frame.get("detections", {}).get("tf_frames", []):
                try:
                    transforms[stamp, child] = buffer.lookup_transform(
                        common.FRAME_ID, child, Time(nanoseconds=stamp))
                except TransformException as error:
                    print(f"no transform for {child}: {error}", flush=True)
    finally:
        if process is not None:
            clean = stop(process)
        node.destroy_node()
        rclpy.try_shutdown()
    del listener
    return frames, scenes, latency, transforms, clean


def match(names, poses, truths):
    """Estimated translation matched to labels of its class, nearest first."""
    import numpy as np

    pairs = sorted((float(np.linalg.norm(T[:3, 3] - truth.T_cam_obj[:3, 3])), i, j)
                   for i, (name, T) in enumerate(zip(names, poses))
                   for j, truth in enumerate(truths) if truth.name == name)
    matched, used = {}, set()
    for _, i, j in pairs:
        if i not in used and j not in matched:
            matched[j] = poses[i]
            used.add(i)
    return matched


def evaluate(seeds, frames, scenes, latency, transforms, clean):
    """Metrics, checks and the debug images of the received results."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from pose6d import geometry, pose_metrics
    from pose6d.generator import generate_frame
    from pose6d_ros2 import common

    checks = {name: True for name in (
        "all_scenes_received", "poses_non_empty", "unit_quaternions", "tf_matches_poses",
        "markers_match_poses", "pass_rate", "no_leftover_processes")}
    checks["no_leftover_processes"] = clean
    by_seed = {seed: stamp for stamp, seed in scenes.items()
               if len(frames.get(stamp, {})) == 4}
    checks["all_scenes_received"] = sorted(by_seed) == sorted(seeds)
    parts = received = tf_verified = markers_verified = passed = 0
    delays, compute, providers, images, per_scene = [], [], set(), [], []

    for seed in seeds:
        truths = generate_frame(seed).objects
        parts += len(truths)
        if seed not in by_seed:
            continue
        stamp = by_seed[seed]
        frame = frames[stamp]
        poses, detections = frame["poses"], frame["detections"]
        names, children = detections["classes"], detections["tf_frames"]
        count = len(poses.poses)
        received += count
        providers.add(detections["provider"])
        delays.append(latency[stamp])
        compute.append(detections["compute_ms"])
        images.append((seed, common.image_to_numpy(frame["debug"])))
        checks["poses_non_empty"] &= count > 0 and count == len(names)

        markers = {(m.ns, m.id): m for m in frame["markers"].markers if m.action == m.ADD}
        expected = {(ns, i) for ns in ("wireframe", "axes", "label") for i in range(count)}
        checks["markers_match_poses"] &= set(markers) == expected

        estimates = []
        for i, (pose, child) in enumerate(zip(poses.poses, children)):
            p, q = pose.position, pose.orientation
            position = np.array([p.x, p.y, p.z])
            quat = np.array([q.x, q.y, q.z, q.w])
            checks["unit_quaternions"] &= bool(abs(np.linalg.norm(quat) - 1) < 1e-3)
            estimates.append(geometry.pose_matrix(
                Rotation.from_quat(quat).as_matrix(), position))
            transform = transforms.get((stamp, child))
            if transform is not None:
                t, r = transform.transform.translation, transform.transform.rotation
                if (np.allclose([t.x, t.y, t.z], position, atol=1e-6)
                        and abs(np.dot([r.x, r.y, r.z, r.w], quat)) > 1 - 1e-6
                        and stamp_ns(transform.header.stamp) == stamp):
                    tf_verified += 1
            wireframe, axes = markers.get(("wireframe", i)), markers.get(("axes", i))
            label = markers.get(("label", i))
            if (wireframe and axes and label and wireframe.pose == pose and axes.pose == pose
                    and label.text.startswith(names[i])):
                markers_verified += 3

        matched = match(names, estimates, truths)
        scene_passed = 0
        for j, T in matched.items():
            errors = pose_metrics.pose_errors(truths[j].name, T, truths[j].T_cam_obj)
            scene_passed += pose_metrics.passes(truths[j].name, errors["add_s_metric"], 0.10)
        passed += scene_passed
        per_scene.append({"seed": seed, "ground_truth_parts": len(truths),
                          "poses": count, "passed": scene_passed,
                          "latency_ms": latency[stamp], "compute_ms": detections["compute_ms"]})

    rate = passed / max(parts, 1)
    checks["tf_matches_poses"] = received > 0 and tf_verified == received
    checks["markers_match_poses"] &= markers_verified == 3 * received
    checks["pass_rate"] = rate >= MIN_PASS_RATE
    metrics = {
        "seeds": list(seeds), "scenes": len(by_seed), "ground_truth_parts": parts,
        "poses_received": received, "tf_transforms_verified": tf_verified,
        "markers_verified": markers_verified, "add_s_10_passed": passed,
        "add_s_10_rate": rate, "min_pass_rate": MIN_PASS_RATE,
        "detector_provider": ", ".join(sorted(providers)),
        "publish_period_s": PERIOD,
        "median_latency_ms": float(np.median(delays)) if delays else None,
        "median_compute_ms": float(np.median(compute)) if compute else None,
        "latency_scope": "latency is from the image stamp to reception of the PoseArray; "
                         "compute is the estimator call alone",
        "checks": {name: bool(value) for name, value in checks.items()},
        "per_scene": per_scene,
    }
    return metrics, images


def preview(metrics, images, path):
    """Grid of the received debug images, three per row, with a summary cell."""
    import cv2
    import numpy as np

    def text(image, value, origin, scale, thickness=1):
        cv2.putText(image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20),
                    thickness, cv2.LINE_AA)

    cells = []
    for seed, image in images:
        caption = np.full((34, image.shape[1], 3), 255, np.uint8)
        text(caption, f"test seed {seed}", (8, 24), 0.7)
        cells.append(np.vstack([caption, image]))
    summary = np.full_like(cells[0], 255)
    lines = [f"Scenes: {metrics['scenes']}",
             f"Ground-truth parts: {metrics['ground_truth_parts']}",
             f"Poses received: {metrics['poses_received']}",
             f"ADD(-S) < 10% diameter: {metrics['add_s_10_passed']} of "
             f"{metrics['ground_truth_parts']}",
             f"Median latency: {metrics['median_latency_ms'] / 1000:.2f} s",
             f"Detector: {metrics['detector_provider'].replace('ExecutionProvider', '')}",
             "Axes: x red, y green, z blue"]
    for row, line in enumerate(lines):
        text(summary, line, (40, 100 + 52 * row), 0.8)
    cells.append(summary)
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % 3)
    gap = 6
    cells = [cv2.copyMakeBorder(c, gap, gap, gap, gap, cv2.BORDER_CONSTANT,
                                value=(255, 255, 255)) for c in cells]
    grid = np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)])
    title = np.full((64, grid.shape[1], 3), 255, np.uint8)
    text(title, "ROS 2 end to end: overlays received on /pose6d/debug_image", (14, 43), 1.1, 2)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack([title, grid]), cv2.COLOR_RGB2BGR))


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20000, 20005)))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    reason = unavailable()
    if reason:
        sys.exit(reason)
    if os.environ.get(PREPARED) != "1":
        # A private, local-only domain keeps other ROS 2 systems out of the test.
        os.environ["ROS_DOMAIN_ID"] = str(random.randint(1, 100))
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        prepare()
    signal.signal(signal.SIGTERM, interrupt)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames, scenes, latency, transforms, clean = collect(args.seeds, args.timeout)
    metrics, images = evaluate(args.seeds, frames, scenes, latency, transforms, clean)
    (args.output_dir / "ros2_e2e_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if images:
        preview(metrics, images, args.output_dir / "ros2_e2e_preview.png")
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_scene"}, indent=2))
    failed = [name for name, value in metrics["checks"].items() if not value]
    if failed:
        sys.exit(f"failed checks: {', '.join(failed)}")


if __name__ == "__main__":
    main()
