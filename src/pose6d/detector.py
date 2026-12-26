"""Single-stage anchor-free 2D part detector with a static ONNX graph.

A ResNet18 backbone and a top-down FPN feed one dense head at stride 4. For
every cell the network predicts one heatmap logit per class and the distances
from the cell center to the four box sides, in stride units. Peak extraction
and NMS are done in numpy, outside the graph.

Boxes are [x1, y1, x2, y2] in pixel-edge coordinates, so a mask covering
columns u_min..u_max spans x1 = u_min to x2 = u_max + 1.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from torch import nn

from . import cad

HEIGHT, WIDTH, STRIDE = 480, 640, 4
NUM_CLASSES = len(cad.PART_NAMES)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OUTPUT_NAMES = ("heatmap", "distances")


def _conv_block(inputs, outputs, kernel=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class Detector(nn.Module):
    """Input: RGB in [0, 1], shape (N, 3, H, W) with H and W divisible by 32."""

    def __init__(self, pretrained=False, channels=96):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.lateral = nn.ModuleList(nn.Conv2d(c, channels, 1) for c in (64, 128, 256, 512))
        self.smooth = nn.ModuleList(_conv_block(channels, channels) for _ in range(3))
        self.heatmap_head = nn.Sequential(_conv_block(channels, channels),
                                          nn.Conv2d(channels, NUM_CLASSES, 1))
        self.box_head = nn.Sequential(_conv_block(channels, channels),
                                      _conv_block(channels, channels),
                                      nn.Conv2d(channels, 4, 1))
        nn.init.constant_(self.heatmap_head[-1].bias, -4.6)
        nn.init.normal_(self.box_head[-1].weight, std=0.01)
        nn.init.constant_(self.box_head[-1].bias, 8.0)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        x = self.stem((image - self.mean) / self.std)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        x = self.lateral[3](features[3])
        for level in (2, 1, 0):
            up = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = self.smooth[level](self.lateral[level](features[level]) + up)
        return self.heatmap_head(x), F.softplus(self.box_head(x))


def preprocess(rgb):
    """uint8 HxWx3 image to a float32 1x3xHxW array in [0, 1]."""
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255.0


def box_iou(a, b):
    """Pairwise IoU of two box arrays, shape (len(a), len(b))."""
    a = np.asarray(a, float).reshape(-1, 4)[:, None]
    b = np.asarray(b, float).reshape(-1, 4)[None]
    size = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = size.prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    return inter / np.maximum(union, 1e-9)


def nms(boxes, scores, threshold=0.5):
    """Indices of the boxes kept by greedy non-maximum suppression."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[box_iou(boxes[best], boxes[order])[0] <= threshold]
    return np.array(keep, int)


def decode(heatmap, distances, score_threshold=0.01, top_k=100, nms_threshold=0.5):
    """Detections of one image from the raw network outputs.

    heatmap is (C, H, W) logits, distances is (4, H, W). Returns boxes (N, 4),
    scores (N,) and class ids (N,) starting at 1, sorted by decreasing score.
    """
    scores = 1.0 / (1.0 + np.exp(-np.clip(heatmap.astype(np.float32), -50, 50)))
    peaks = (scores == maximum_filter(scores, size=(1, 3, 3))) & (scores >= score_threshold)
    classes, rows, cols = np.nonzero(peaks)
    values = scores[classes, rows, cols]
    best = np.argsort(-values, kind="stable")[:top_k]
    classes, rows, cols, values = classes[best], rows[best], cols[best], values[best]

    centers = (np.stack([cols, rows, cols, rows], 1) + 0.5) * STRIDE
    offsets = distances[:, rows, cols].T.astype(np.float32) * STRIDE
    boxes = centers + offsets * np.array([-1, -1, 1, 1])
    limit = np.array([heatmap.shape[2], heatmap.shape[1]] * 2) * STRIDE
    boxes = np.clip(boxes, 0, limit)

    keep = [np.nonzero(classes == c)[0] for c in np.unique(classes)]
    keep = [index[nms(boxes[index], values[index], nms_threshold)] for index in keep]
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    keep = keep[np.argsort(-values[keep], kind="stable")]
    return boxes[keep].astype(np.float32), values[keep], classes[keep] + 1


def export_onnx(model, path, height=HEIGHT, width=WIDTH):
    """Write a static-shape, opset 17 ONNX graph of the raw network."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    dummy = torch.zeros(1, 3, height, width, device=next(model.parameters()).device)
    torch.onnx.export(model, (dummy,), str(path), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=list(OUTPUT_NAMES))
    return path


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Detector()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()
