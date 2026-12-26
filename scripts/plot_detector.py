"""Render the detection preview and the accuracy and latency chart."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.patheffects as effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from pose6d import backends, cad, detection_data, detection_metrics, detector  # noqa: E402

# Okabe-Ito colorblind-safe palette.
ORANGE, SKY, GREEN, YELLOW = "#E69F00", "#56B4E9", "#009E73", "#F0E442"
BLUE, VERMILLION, PURPLE = "#0072B2", "#D55E00", "#CC79A7"
CLASS_COLORS = dict(zip(cad.PART_NAMES, (ORANGE, SKY, GREEN, YELLOW)))
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"
OUTLINE = [effects.withStroke(linewidth=3.5, foreground="black")]


def pick_scenes(records, count=4):
    """First test scenes with two visible distractors and at least three parts."""
    chosen = [i for i, r in enumerate(records)
              if len(r["distractors"]) >= 2 and len(r["objects"]) >= 3]
    return chosen[:count]


def rectangle(axis, box, color, width, style="-"):
    x1, y1, x2, y2 = box
    patch = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                      linewidth=width, linestyle=style)
    patch.set_path_effects([effects.withStroke(linewidth=width + 1.6, foreground="black")])
    axis.add_patch(patch)


def overlapping(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def caption(axis, box, text, color, taken):
    """Place a label next to its box, away from the labels already drawn."""
    renderer = axis.figure.canvas.get_renderer()
    x1, y1, x2, y2 = box
    candidates = [(x1, y1 - 4, "bottom", "left"), (x2, y1 - 4, "bottom", "right"),
                  (x2 + 4, y1, "top", "left"), (x1 - 4, y1, "top", "right"),
                  (x1, y2 + 4, "top", "left"), (x2, y2 + 4, "top", "right"),
                  (x1, y1 + 4, "top", "left")]
    candidates += [(x1, y1 - 4 - 22 * k, "bottom", "left") for k in (1, 2, 3)]
    for x, y, vertical, horizontal in candidates:
        artist = axis.text(x, y, text, color=color, fontsize=10.5, fontweight="bold",
                           va=vertical, ha=horizontal, zorder=5,
                           bbox={"facecolor": "#111111", "edgecolor": "none",
                                 "alpha": 0.85, "pad": 2})
        extent = artist.get_window_extent(renderer).transformed(axis.transData.inverted())
        area = [extent.xmin, extent.ymin, extent.xmax, extent.ymax]
        inside = (area[0] >= 2 and area[2] <= detector.WIDTH - 2
                  and area[1] >= 2 and area[3] <= detector.HEIGHT - 2)
        if inside and not any(overlapping(area, other) for other in taken):
            taken.append(area)
            return
        artist.remove()
    axis.text(x1, y1, text, color=color, fontsize=10.5, fontweight="bold")


def preview(images, records, run, threshold, output):
    scenes = pick_scenes(records)
    figure, axes = plt.subplots(2, 2, figsize=(14, 11.6), dpi=110)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.915, bottom=0.075,
                           wspace=0.02, hspace=0.09)
    for axis, index in zip(axes.flat, scenes):
        image, record = images[index], records[index]
        heat, dist = run(detector.preprocess(image))
        detections = detector.decode(heat[0], dist[0], threshold)
        fooled = detection_metrics.distractor_false_positives(
            [detections], [record], threshold)["fooled_distractors"]
        axis.imshow(image, extent=(0, detector.WIDTH, detector.HEIGHT, 0))
        axis.set_axis_off()
        axis.set_title(f"test seed {record['seed']}: {len(record['objects'])} parts, "
                       f"{len(record['distractors'])} distractors, {fooled} distractors detected",
                       fontsize=12, color=INK)
        figure.canvas.draw()
        taken = []
        for box, score, class_id in zip(*detections):
            name = cad.PART_NAMES[class_id - 1]
            rectangle(axis, box, CLASS_COLORS[name], 2.2)
            caption(axis, box, f"{name} {score:.2f}", CLASS_COLORS[name], taken)
        for truth in record["objects"]:
            x1, y1, x2, y2 = detection_data.edge_box(truth["bbox"])
            axis.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, zorder=4,
                                     edgecolor="white", linewidth=1.1, linestyle=(0, (4, 4))))
        for distractor in record["distractors"]:
            box = detection_data.edge_box(distractor["bbox"])
            rectangle(axis, box, PURPLE, 2.0, (0, (1, 1.5)))
            caption(axis, box, "distractor", PURPLE, taken)

    figure.suptitle(f"Held-out test scenes: predictions at score threshold {threshold:.2f} "
                    "against ground truth", fontsize=15, color=INK, y=0.975)
    handles = [Line2D([], [], color=c, linewidth=4, label=f"predicted {n}")
               for n, c in CLASS_COLORS.items()]
    handles.append(Line2D([], [], color="#777777", linewidth=2, linestyle=(0, (4, 3)),
                          label="ground truth (white dashed)"))
    handles.append(Line2D([], [], color=PURPLE, linewidth=3, linestyle=(0, (1, 1.5)),
                          label="distractor (not a target)"))
    figure.legend(handles=handles, loc="lower center", ncols=3, fontsize=11, frameon=False)
    figure.savefig(output)
    plt.close(figure)


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=INK, labelsize=11)
    axis.set_axisbelow(True)


def chart(report, output):
    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 6.4), dpi=120,
                                         gridspec_kw={"width_ratios": [1, 1.15]})
    figure.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.42)

    per_class = report["accuracy"]["per_class"]
    names = [*per_class, "mean"]
    ap50 = [v["ap50"] for v in per_class.values()] + [report["accuracy"]["map50"]]
    ap = [v["ap50_95"] for v in per_class.values()] + [report["accuracy"]["map50_95"]]
    x = np.arange(len(names))
    for offset, values, color, label in ((-0.2, ap50, BLUE, "AP@0.5"),
                                         (0.2, ap, ORANGE, "AP@0.5:0.95")):
        bars = left.bar(x + offset, values, 0.38, color=color, label=label)
        left.bar_label(bars, fmt="%.3f", padding=2, fontsize=9.5, color=INK)
    ticks = {"l_bracket": "L-bracket", "flanged_collar": "flanged\ncollar",
             "t_slot_block": "T-slot\nblock", "hex_nut": "hex\nnut"}
    left.set_xticks(x, [ticks.get(n, n) for n in names])
    left.set_ylim(0, 1.08)
    left.set_ylabel("average precision", fontsize=11)
    left.grid(axis="y", color=GRID)
    left.set_title("Accuracy on the held-out test split", fontsize=13, pad=30)
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    style(left)

    entries = list(report["backends"].values())
    y = np.arange(len(entries))
    median = [e["latency"]["median_ms"] for e in entries]
    p95 = [e["latency"]["p95_ms"] for e in entries]
    for offset, values, color, label in ((-0.2, median, BLUE, "median"),
                                         (0.2, p95, SKY, "p95")):
        right.barh(y + offset, values, 0.38, color=color, label=label)
    for row, entry in enumerate(entries):
        latency = entry["latency"]
        right.text(max(median[row], p95[row]) * 1.08, row,
                   f"{latency['median_ms']:.2f} / {latency['p95_ms']:.2f} ms\n"
                   f"{latency['fps']:.0f} FPS", va="center", fontsize=10, color=INK)
    right.set_xscale("log")
    right.set_xlim(min(median) / 3, max(p95) * 5)
    right.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    right.set_yticks(y, [e["name"].replace(" (", "\n(") for e in entries])
    right.invert_yaxis()
    right.set_xlabel("latency in ms, log scale (lower is better)", fontsize=11)
    right.grid(axis="x", color=GRID)
    right.set_title("Batch-1 network latency and throughput", fontsize=13, pad=30)
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    style(right)

    shape = report["model"]["input_shape"]
    figure.text(0.5, 0.02, f"{report['environment']['gpu']}; input {shape[3]}x{shape[2]}; "
                "timing covers the network and host transfers, not pre- or postprocessing; "
                "FPS = 1000 / median", ha="center", fontsize=10, color=MUTED)
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "parts2d")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints" / "detector_best.pt")
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "outputs" / "detector_metrics.json")
    args = parser.parse_args()

    report = json.loads(args.metrics.read_text())
    images, records = detection_data.load_split(args.data / "test")
    preview(images, records, backends.torch_runner(args.checkpoint),
            report["operating_point"]["threshold"], ROOT / "outputs" / "detector_preview.png")
    chart(report, ROOT / "outputs" / "detector_benchmark.png")


if __name__ == "__main__":
    main()
