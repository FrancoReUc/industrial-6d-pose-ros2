"""Loading of the detection dataset written by scripts/generate_dataset.py."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def edge_box(bbox):
    """Inclusive pixel box to pixel-edge coordinates."""
    return [bbox[0], bbox[1], bbox[2] + 1, bbox[3] + 1]


def load_split(directory):
    """Images (N, H, W, 3) uint8 and the annotation record of every image."""
    directory = Path(directory)
    records = json.loads((directory / "annotations.json").read_text())
    images = None
    for i, record in enumerate(records):
        image = np.asarray(Image.open(directory / "images" / f"{record['seed']:05d}.png"))
        if images is None:
            images = np.empty((len(records), *image.shape), np.uint8)
        images[i] = image
    return images, records
