"""Render outputs/scene_preview.png from four randomized scenes."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pose6d import cad, generator, overlay, verify  # noqa: E402

MARGIN, TITLE, LEGEND = 12, 34, 44
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (25, 25, 25)


def text(image, string, origin, scale=0.55, color=INK):
    cv2.putText(image, string, origin, FONT, scale, color, 1, cv2.LINE_AA)


def panel(image, title):
    """Image with a title strip above it."""
    strip = np.full((TITLE, image.shape[1], 3), 255, np.uint8)
    text(strip, title, (4, 23))
    return np.vstack([strip, image])


def depth_colors(depth):
    """Color-mapped depth with a scale bar; missing pixels are black."""
    valid = depth > 0
    near, far = np.percentile(depth[valid], [1, 99])
    level = np.clip((depth - near) / (far - near) * 255, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(cv2.applyColorMap(level, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    image[~valid] = 0
    ramp = np.tile(np.linspace(0, 255, 160).astype(np.uint8), (10, 1))
    bar = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    cv2.rectangle(image, (8, 446), (264, 472), (255, 255, 255), -1)
    image[454:464, 56:216] = bar
    text(image, f"{near:.2f}", (14, 464), 0.4)
    text(image, f"{far:.2f} m", (220, 464), 0.4)
    return image


def instance_colors(frame):
    """Instance mask as an image; distractors are light gray."""
    image = np.zeros((*frame.mask.shape, 3), np.uint8)
    image[frame.mask > 0] = 170
    for label in frame.objects:
        image[frame.mask == label.instance_id] = overlay.CLASS_COLORS[label.name]
    return image


def legend(width):
    strip = np.full((LEGEND, width, 3), 255, np.uint8)
    entries = [(overlay.CLASS_COLORS[n], n) for n in cad.PART_NAMES]
    entries.append(((170, 170, 170), "distractor (mask only)"))
    entries += [(c, f"{a} axis") for a, c in zip("xyz", overlay.AXIS_COLORS)]
    x = MARGIN
    for color, label in entries:
        cv2.rectangle(strip, (x, 16), (x + 30, 28), color, -1)
        cv2.rectangle(strip, (x, 16), (x + 30, 28), INK, 1)
        text(strip, label, (x + 38, 28))
        x += 38 + cv2.getTextSize(label, FONT, 0.55, 1)[0][0] + 36
    return strip


def compose(frames):
    """Two rows: four overlays on the left, depth and mask on the right."""
    first = frames[0]
    panels = [panel(overlay.draw_labels(f), f"seed {f.seed}: 2D boxes, pose axes, visible CAD edges")
              for f in frames]
    panels.insert(2, panel(depth_colors(first.depth), f"seed {first.seed}: noisy depth"))
    panels.append(panel(instance_colors(first), f"seed {first.seed}: instance mask"))
    gap = np.full((panels[0].shape[0], MARGIN, 3), 255, np.uint8)
    rows = [np.hstack([gap, panels[i], gap, panels[i + 1], gap, panels[i + 2], gap])
            for i in (0, 3)]
    return np.vstack([*rows, legend(rows[0].shape[1])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs=4, default=[3, 7, 11, 21])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "scene_preview.png")
    args = parser.parse_args()

    frames = [generator.generate_frame(seed) for seed in args.seeds]
    for frame in frames:
        for label in frame.objects:
            score, error = verify.alignment(frame, label)
            print(f"seed {frame.seed} {label.name}: visibility {label.visibility:.2f}, "
                  f"silhouette IoU {score:.4f}, median depth error {error * 1000:.3f} mm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(compose(frames)).save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
