"""Render the 6D pose preview, benchmark chart and demo animation.

The preview and the animation run the estimator on test scenes; the chart reads
outputs/pose6d_metrics.json, written by scripts/eval_pose6d.py.

Scenes are chosen by a fixed rule, not by result: the test seeds with at least
three labeled parts, in order. The preview takes the first four of them and the
animation the following seven.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from eval_pose6d import match  # noqa: E402
from pose6d import cad, geometry, overlay, pose_metrics  # noqa: E402
from pose6d.generator import generate_frame  # noqa: E402
from pose6d.pose_estimator import PoseEstimator  # noqa: E402

# Okabe-Ito colorblind-safe palette.
ORANGE, SKY, GREEN, YELLOW = "#E69F00", "#56B4E9", "#009E73", "#F0E442"
BLUE, VERMILLION, PURPLE = "#0072B2", "#D55E00", "#CC79A7"
CLASS_COLORS = dict(zip(cad.PART_NAMES, (ORANGE, SKY, PURPLE, YELLOW)))
AXIS_COLORS = (VERMILLION, GREEN, BLUE)
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"
LABELS = {"l_bracket": "L-bracket", "flanged_collar": "flanged collar",
          "t_slot_block": "T-slot block", "hex_nut": "hex nut"}
VARIANTS = (("coarse", "coarse: FPFH + RANSAC", SKY),
            ("single", "+ ICP on that hypothesis", ORANGE),
            ("full", "full: multi-hypothesis + ICP", BLUE))
SCALE = 2


def rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def draw_pose(image, name, T, K, color, axes=True, thickness=2):
    """Wireframe of one pose, hiding only the edges the part itself occludes.

    Scene occlusion is deliberately ignored, so that no ground truth is needed
    and pose errors stay visible. image and K are at the same resolution.
    """
    part = cad.load_part(name)
    _, depth = geometry.rasterize(part.vertices, part.triangles, K, T, image.shape[:2])
    depth = np.where(np.isfinite(depth), depth, 10.0).astype(np.float32)
    label = SimpleNamespace(name=name, T_cam_obj=T)
    overlay.draw_wireframe(image, label, K, depth, (20, 20, 20), thickness + 2)
    overlay.draw_wireframe(image, label, K, depth, rgb(color), thickness)
    if axes:
        overlay.draw_axes(image, label, K, [rgb(c) for c in AXIS_COLORS], thickness + 1)


def upscale(frame):
    """Image and intrinsics at SCALE times the resolution."""
    image = cv2.resize(frame.rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    K = frame.K.copy()
    K[:2] *= SCALE
    K[:2, 2] += 0.5 * (SCALE - 1)
    return image, K


def outcomes(frame, results):
    """(label, matched result, errors or None) of every labeled part."""
    rows = []
    for truth, result in zip(frame.objects, match(results, frame.objects)):
        errors = None
        if result is not None and result.T_cam_obj is not None:
            errors = pose_metrics.pose_errors(truth.name, result.T_cam_obj, truth.T_cam_obj)
        rows.append((truth, result, errors))
    return rows


def describe(name, errors):
    """Readout text, badge text and badge color of one labeled part."""
    if errors is None:
        return f"{LABELS[name]}: no pose", "MISSED", MUTED
    kind = "ADD-S" if name == "hex_nut" else "ADD"
    passed = pose_metrics.passes(name, errors["add_s_metric"], 0.10)
    text = (f"{LABELS[name]}: t {1000 * errors['translation_m']:.1f} mm, "
            f"{kind} {1000 * errors['add_s_metric']:.1f} mm")
    return text, f"{kind} {'PASS' if passed else 'FAIL'}", GREEN if passed else VERMILLION


def select_scenes(estimator, first_seed, count):
    scenes, seed = [], first_seed
    while len(scenes) < count:
        frame = generate_frame(seed)
        if len(frame.objects) >= 3:
            results, _ = estimator.estimate(frame.rgb, frame.depth, frame.K)
            scenes.append((frame, results))
        seed += 1
    return scenes


def alignment_axis(figure, spec, results, elevation, azimuth, title):
    """3D view of the segmented scene points and the CAD clouds at their poses."""
    axis = figure.add_subplot(spec, projection="3d")
    everything = []
    for result in results:
        if result.T_cam_obj is None:
            continue
        points, _ = cad.load_part(result.name).sample_surface(2500, seed=2)
        model = geometry.transform_points(result.T_cam_obj, points)
        scene = result.scene_points
        everything.append(scene)
        # Plot coordinates: camera x right, depth away, up.
        for cloud, color, size, alpha in ((model, CLASS_COLORS[result.name], 1.2, 0.45),
                                          (scene[::2], INK, 1.6, 0.8)):
            axis.scatter(cloud[:, 0], cloud[:, 2], -cloud[:, 1], s=size, c=color,
                         alpha=alpha, linewidths=0, depthshade=False)
    everything = np.concatenate(everything)[:, [0, 2, 1]] * [1, 1, -1]
    center = 0.5 * (everything.min(0) + everything.max(0))
    half = 0.5 * np.ptp(everything, axis=0).max() + 0.01
    axis.set_xlim(center[0] - half, center[0] + half)
    axis.set_ylim(center[1] - half, center[1] + half)
    axis.set_zlim(center[2] - half, center[2] + half)
    axis.set_box_aspect((1, 1, 1), zoom=1.2)
    axis.view_init(elevation, azimuth)
    axis.set_xticklabels([])
    axis.set_yticklabels([])
    axis.set_zticklabels([])
    axis.set_title(title, fontsize=12, color=INK)


def preview(scenes, output):
    figure = plt.figure(figsize=(19, 14.2), dpi=110)
    grid = figure.add_gridspec(2, 3, width_ratios=[1, 1, 0.86], left=0.008, right=0.99,
                               top=0.918, bottom=0.165, wspace=0.03, hspace=0.34)
    for index, (frame, results) in enumerate(scenes):
        axis = figure.add_subplot(grid[index // 2, index % 2])
        image, K = upscale(frame)
        for result in results:
            if result.T_cam_obj is not None:
                draw_pose(image, result.name, result.T_cam_obj, K, CLASS_COLORS[result.name])
        axis.imshow(image)
        axis.set_axis_off()
        axis.set_title(f"test seed {frame.seed}", fontsize=13, color=INK)
        for row, (truth, _, errors) in enumerate(outcomes(frame, results)):
            text, badge, color = describe(truth.name, errors)
            y = -0.045 - 0.062 * row
            axis.plot([0.03], [y], "s", color=CLASS_COLORS[truth.name], markersize=10,
                      markeredgecolor=INK, transform=axis.transAxes, clip_on=False)
            axis.text(0.06, y, text, transform=axis.transAxes, fontsize=11.5,
                      va="center", color=INK)
            axis.text(0.98, y, badge, transform=axis.transAxes, fontsize=10.5,
                      va="center", ha="right", color="white", fontweight="bold",
                      bbox={"facecolor": color, "edgecolor": "none", "pad": 2.5})

    frame, results = scenes[0]
    alignment_axis(figure, grid[0, 2], results, 40, -65,
                   f"3D alignment, seed {frame.seed}: oblique view")
    alignment_axis(figure, grid[1, 2], results, 89, -90,
                   f"3D alignment, seed {frame.seed}: top view (x, depth)")
    figure.suptitle("6D pose estimation from detector boxes and noisy depth "
                    "(held-out test scenes)", fontsize=16, color=INK, y=0.975)
    handles = [Line2D([], [], color=c, linewidth=5, label=LABELS[n])
               for n, c in CLASS_COLORS.items()]
    handles += [Line2D([], [], color=c, linewidth=3, label=f"object {a} axis")
                for a, c in zip("xyz", AXIS_COLORS)]
    handles.append(Line2D([], [], color=INK, marker="o", linestyle="none",
                          label="segmented depth points (3D)"))
    figure.legend(handles=handles, loc="lower center", ncols=8, fontsize=11, frameon=False,
                  bbox_to_anchor=(0.5, 0.004))
    figure.savefig(output)
    plt.close(figure)


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=INK, labelsize=11)
    axis.set_axisbelow(True)


def chart(report, output):
    figure = plt.figure(figsize=(17, 8.2), dpi=120)
    grid = figure.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1.5, 1],
                               left=0.055, right=0.98, top=0.86, bottom=0.09,
                               wspace=0.2, hspace=0.55)
    left = figure.add_subplot(grid[:, 0])
    results = report["results"]
    names = [*cad.PART_NAMES, "overall"]
    entries = [results["per_class"][n] for n in cad.PART_NAMES] + [results["overall"]]
    x = np.arange(len(names))
    for k, (variant, label, color) in enumerate(VARIANTS):
        values = [100 * e[variant]["pass_10"] for e in entries]
        bars = left.bar(x + 0.28 * (k - 1), values, 0.27, color=color, label=label)
        left.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color=INK)
    left.set_xticks(x, [f"{LABELS.get(n, n).replace(' ', chr(10))}\nn={e['objects']}"
                        for n, e in zip(names, entries)])
    left.set_ylim(0, 108)
    left.set_ylabel("parts passing ADD(-S) < 10% of diameter (%)", fontsize=11)
    left.grid(axis="y", color=GRID)
    left.set_title("Pose pass rate (missed detections count as failures)", fontsize=13, pad=34)
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False,
                fontsize=10.5)
    style(left)

    errors = figure.add_subplot(grid[0, 1])
    groups = [[r for r in report["objects"] if r["variants"] and n in (r["name"], "overall")]
              for n in names]
    for offset, variant, color in ((-0.18, "coarse", SKY), (0.18, "full", BLUE)):
        data = [[1000 * r["variants"][variant]["translation_m"] for r in g] for g in groups]
        boxes = errors.boxplot(data, positions=x + offset, widths=0.3, patch_artist=True,
                               manage_ticks=False,
                               flierprops={"markersize": 2.5, "markeredgecolor": MUTED},
                               medianprops={"color": INK, "linewidth": 1.8})
        for box in boxes["boxes"]:
            box.set_facecolor(color)
        if variant == "full":
            for position, values in zip(x, data):
                errors.text(position, 1.02, f"{np.median(values):.2f}", ha="center",
                            va="bottom", fontsize=10, color=BLUE, fontweight="bold",
                            transform=errors.get_xaxis_transform())
    errors.set_yscale("log")
    errors.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    errors.set_xticks(x, [LABELS.get(n, n).replace(" ", "\n") for n in names])
    errors.set_xlim(-0.6, len(names) - 0.4)
    errors.set_ylabel("translation error (mm, log)", fontsize=11)
    errors.grid(axis="y", color=GRID)
    errors.set_title("Translation error of detected parts (number: full median, mm)",
                     fontsize=13, pad=22)
    errors.legend(handles=[Patch(color=SKY, label="coarse"), Patch(color=BLUE, label="full")],
                  loc="lower left", frameon=False, ncols=2)
    style(errors)

    latency = figure.add_subplot(grid[1, 1])
    stages = (("detection_ms", "2D ONNX detector\n(per frame)", ORANGE),
              ("segmentation_ms", "segmentation\n(per part)", GREEN),
              ("global_ms", "global registration\n(per part)", SKY),
              ("icp_ms", "ICP and selection\n(per part)", BLUE))
    values = [report["latency"][key]["median_ms"] for key, _, _ in stages]
    bars = latency.barh(range(len(stages)), values, color=[c for _, _, c in stages])
    latency.bar_label(bars, labels=[f"{v:.1f} ms" for v in values], padding=4, fontsize=10)
    latency.set_yticks(range(len(stages)), [label for _, label, _ in stages])
    latency.tick_params(axis="y", labelsize=10)
    latency.invert_yaxis()
    latency.set_xlim(0, 1.18 * max(values))
    latency.set_xlabel("median latency (ms)", fontsize=11)
    latency.grid(axis="x", color=GRID)
    latency.set_title(f"Stage latency; whole frame median "
                      f"{report['latency']['total_ms']['median_ms'] / 1000:.2f} s", fontsize=13)
    style(latency)
    latency.tick_params(axis="y", labelsize=10)

    figure.suptitle(f"{report['dataset']['scenes']} held-out test scenes, "
                    f"{report['dataset']['labeled_parts']} labeled parts, predicted boxes",
                    fontsize=15, color=INK, y=0.975)
    figure.savefig(output)
    plt.close(figure)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


GIF_WIDTH, HEADER, FOOTER = 640, 40, 104
STEPS = ("1. RGB input", "2. ONNX 2D detections", "3. Coarse pose: FPFH + RANSAC",
         "4. Refined pose: multi-hypothesis + ICP")


def gif_frame(image, step, seed, rows=()):
    """One animation frame: step title, image and error readout."""
    canvas = Image.new("RGB", (GIF_WIDTH, HEADER + 480 + FOOTER), (255, 255, 255))
    canvas.paste(Image.fromarray(image), (0, HEADER))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), STEPS[step], font=font(18, True), fill=rgb(INK))
    draw.text((GIF_WIDTH - 10, 12), f"test seed {seed}", font=font(14), fill=rgb(MUTED),
              anchor="ra")
    for row, (name, text, badge, color) in enumerate(rows):
        y = HEADER + 480 + 8 + 23 * row
        draw.rectangle((10, y + 3, 23, y + 16), fill=rgb(CLASS_COLORS[name]), outline=rgb(INK))
        draw.text((32, y + 1), text, font=font(14), fill=rgb(INK))
        if badge:
            draw.rectangle((GIF_WIDTH - 118, y, GIF_WIDTH - 10, y + 20), fill=rgb(color))
            draw.text((GIF_WIDTH - 64, y + 10), badge, font=font(12, True),
                      fill=(255, 255, 255), anchor="mm")
    return canvas


def scene_steps(frame, results):
    """The four animation stages of one scene."""
    detected = frame.rgb.copy()
    listing = []
    for result in results:
        x1, y1, x2, y2 = np.round(result.box).astype(int).tolist()
        color = rgb(CLASS_COLORS[result.name])
        cv2.rectangle(detected, (x1, y1), (x2, y2), (20, 20, 20), 4)
        cv2.rectangle(detected, (x1, y1), (x2, y2), color, 2)
        listing.append((result.name, f"{LABELS[result.name]}: score {result.score:.2f}", "", ""))

    poses = []
    for attribute, axes in (("T_coarse", False), ("T_cam_obj", True)):
        image, K = upscale(frame)
        for result in results:
            if result.T_cam_obj is not None:
                draw_pose(image, result.name, getattr(result, attribute), K,
                          CLASS_COLORS[result.name], axes)
        poses.append(cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA))

    coarse, fine = [], []
    for truth, result, errors in outcomes(frame, results):
        before = None
        if errors is not None:
            before = pose_metrics.pose_errors(truth.name, result.T_coarse, truth.T_cam_obj)
        for target, values in ((coarse, before), (fine, errors)):
            text, badge, color = describe(truth.name, values)
            target.append((truth.name, text, badge, color))
    return [gif_frame(frame.rgb, 0, frame.seed),
            gif_frame(detected, 1, frame.seed, listing),
            gif_frame(poses[0], 2, frame.seed, coarse),
            gif_frame(poses[1], 3, frame.seed, fine)]


def scene_palette(steps):
    """256-color palette that keeps the small accent colors exact.

    Median cut alone merges the thin overlay lines and badges into the
    background colors.
    """
    fixed = [rgb(c) for c in (*CLASS_COLORS.values(), *AXIS_COLORS, GREEN, VERMILLION,
                              MUTED, INK)] + [(255, 255, 255), (20, 20, 20)]
    sheet = Image.fromarray(np.vstack([np.asarray(s) for s in steps]))
    base = sheet.quantize(colors=200, method=Image.Quantize.MEDIANCUT,
                          dither=Image.Dither.NONE).getpalette()[:600]
    palette = Image.new("P", (1, 1))
    palette.putpalette(base + [v for color in fixed for v in color])
    return palette


def animation(scenes, output):
    frames, durations = [], []
    holds = (700, 1000, 1400, 2200)
    for frame, results in scenes:
        steps = scene_steps(frame, results)
        # One palette per scene keeps unchanged pixels identical between steps.
        palette = scene_palette(steps)
        for i, (step, hold) in enumerate(zip(steps, holds)):
            if i:
                frames.append(Image.blend(steps[i - 1], step, 0.5))
                durations.append(90)
            frames.append(step)
            durations.append(hold)
            frames[-1] = frames[-1].quantize(palette=palette, dither=Image.Dither.NONE)
            if i:
                frames[-2] = frames[-2].quantize(palette=palette, dither=Image.Dither.NONE)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "outputs" / "pose6d_metrics.json")
    parser.add_argument("--first-seed", type=int, default=20000)
    args = parser.parse_args()

    report = json.loads(args.metrics.read_text())
    chart(report, ROOT / "outputs" / "pose6d_benchmark.png")
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    scenes = select_scenes(PoseEstimator(), args.first_seed, 11)
    preview(scenes[:4], ROOT / "outputs" / "pose6d_preview.png")
    animation(scenes[4:], ROOT / "outputs" / "pose6d_demo.gif")


if __name__ == "__main__":
    main()
