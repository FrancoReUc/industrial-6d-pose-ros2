"""Generate the RGB detection dataset (single process, resumable).

Each split holds lossless PNG images and one annotations.json. Scenes already
on disk are skipped, so an interrupted run can simply be started again.
"""
import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pose6d import generator  # noqa: E402

SPLITS = {"train": (0, 2000), "val": (10000, 250), "test": (20000, 200)}


def mask_box(mask, instance_id):
    """Inclusive [u_min, v_min, u_max, v_max] and pixel count, or None."""
    rows, cols = np.nonzero(mask == instance_id)
    if not len(rows):
        return None
    return ([int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
            int(len(rows)))


def annotate(frame):
    """Labels of one frame: targets, distractors and ignored target pixels."""
    # Instance ids are fixed by the first draws from the scene seed.
    instances, _ = generator._sample_instances(np.random.default_rng(frame.seed))
    objects = [{"name": o.name, "class_id": o.class_id, "instance_id": o.instance_id,
                "bbox": o.bbox, "visibility": o.visibility} for o in frame.objects]
    labeled = {o.instance_id for o in frame.objects}
    distractors, ignored = [], []
    for instance in instances:
        found = mask_box(frame.mask, instance.instance_id)
        if found is None or instance.instance_id in labeled:
            continue
        entry = {"name": instance.name, "instance_id": instance.instance_id,
                 "bbox": found[0], "visible_pixels": found[1]}
        # Targets below the labeling threshold are neither positives nor negatives.
        (ignored if instance.is_target else distractors).append(entry)
    return {"seed": frame.seed, "objects": objects,
            "distractors": distractors, "ignored": ignored}


def generate_split(directory, first_seed, count):
    images, records = directory / "images", directory / "records"
    images.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    start, made = time.perf_counter(), 0
    for index, seed in enumerate(range(first_seed, first_seed + count)):
        image_path = images / f"{seed:05d}.png"
        record_path = records / f"{seed:05d}.json"
        if not (image_path.exists() and record_path.exists()):
            frame = generator.generate_frame(seed)
            Image.fromarray(frame.rgb).save(image_path, compress_level=3)
            # The record is written last and atomically: it marks completion.
            temporary = record_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(annotate(frame)))
            temporary.replace(record_path)
            made += 1
        if (index + 1) % 100 == 0 or index + 1 == count:
            elapsed = time.perf_counter() - start
            print(f"{directory.name}: {index + 1}/{count}, {made} generated, "
                  f"{elapsed:.0f} s", flush=True)
    frames = [json.loads((records / f"{s:05d}.json").read_text())
              for s in range(first_seed, first_seed + count)]
    (directory / "annotations.json").write_text(json.dumps(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "parts2d")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args()
    start = time.perf_counter()
    for name in args.splits:
        generate_split(args.output / name, *SPLITS[name])
    print(f"total {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
