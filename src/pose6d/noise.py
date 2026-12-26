"""Sensor noise for depth and color images."""
import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter

DEPTH_RANGE = (0.1, 2.0)


def noisy_depth(depth, rng):
    """Depth with range noise and missing pixels (value 0), as float32 meters."""
    sigma = rng.uniform(0.0004, 0.0012) + rng.uniform(0.0008, 0.002) * depth ** 2
    noisy = depth + sigma * rng.standard_normal(depth.shape)

    edges = maximum_filter(depth, 3) - minimum_filter(depth, 3) > 0.01
    missing = binary_dilation(edges) & (rng.random(depth.shape) < rng.uniform(0.3, 0.7))
    missing |= rng.random(depth.shape) < rng.uniform(0.001, 0.008)

    rows, cols = np.ogrid[:depth.shape[0], :depth.shape[1]]
    for _ in range(rng.integers(2, 7)):
        cy, cx = rng.uniform(0, depth.shape[0]), rng.uniform(0, depth.shape[1])
        ry, rx = rng.uniform(3, 11, 2)
        missing |= ((rows - cy) / ry) ** 2 + ((cols - cx) / rx) ** 2 < 1

    missing |= (depth < DEPTH_RANGE[0]) | (depth > DEPTH_RANGE[1])
    noisy[missing] = 0
    return noisy.astype(np.float32)


def noisy_rgb(rgb, rng):
    """RGB image with additive Gaussian noise."""
    noise = rng.uniform(1.0, 5.0) * rng.standard_normal(rgb.shape)
    return np.clip(np.round(rgb + noise), 0, 255).astype(np.uint8)
