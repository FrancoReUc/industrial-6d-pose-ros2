"""Average precision, precision/recall and distractor false positives.

A detection is a tuple (boxes, scores, class_ids) per image, as returned by
detector.decode. A record is the annotation of one image from the dataset.
AP follows the COCO definition with 101 recall points. Detections that only hit
an ignored region (a target too occluded to be labeled) are not counted.
"""
import numpy as np

from . import cad
from .detection_data import edge_box
from .detector import box_iou

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def coverage(boxes, regions):
    """Fraction of each box area that lies inside each region."""
    a = np.asarray(boxes, float).reshape(-1, 4)[:, None]
    b = np.asarray(regions, float).reshape(-1, 4)[None]
    size = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    return size.prod(-1) / np.maximum((a[..., 2:] - a[..., :2]).prod(-1), 1e-9)


def match(detections, record, class_id, iou_threshold):
    """Greedy matching of one class in one image.

    Returns the scores and true-positive flags of the counted detections,
    ordered by decreasing score, and the number of ground truth boxes.
    """
    boxes, scores, classes = detections
    selected = classes == class_id
    boxes, scores = boxes[selected], scores[selected]
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    name = cad.PART_NAMES[class_id - 1]
    truth = [edge_box(o["bbox"]) for o in record["objects"] if o["class_id"] == class_id]
    ignored = [edge_box(o["bbox"]) for o in record["ignored"] if o["name"] == name]

    ious, inside = box_iou(boxes, truth), coverage(boxes, ignored)
    used = np.zeros(len(truth), bool)
    hit, counted = np.zeros(len(boxes), bool), np.ones(len(boxes), bool)
    for i in range(len(boxes)):
        free = np.where(~used, ious[i], -1.0)
        if len(free) and free.max() >= iou_threshold:
            used[free.argmax()] = True
            hit[i] = True
        elif (inside[i] > 0.5).any():
            counted[i] = False
    return scores[counted], hit[counted], len(truth)


def average_precision(scores, hits, total):
    """101-point interpolated average precision."""
    if total == 0:
        return float("nan")
    hits = hits[np.argsort(-scores, kind="stable")]
    true_positives = np.cumsum(hits)
    recall = true_positives / total
    precision = true_positives / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(precision, 0.0)[index].mean())


def _pooled(detections, records, class_id, iou_threshold):
    parts = [match(d, r, class_id, iou_threshold) for d, r in zip(detections, records)]
    scores = np.concatenate([p[0] for p in parts])
    hits = np.concatenate([p[1] for p in parts])
    return scores, hits, sum(p[2] for p in parts)


def evaluate_ap(detections, records):
    """Per-class and mean AP at IoU 0.5 and averaged over 0.5:0.95."""
    per_class = {}
    for class_id, name in enumerate(cad.PART_NAMES, 1):
        values = [average_precision(*_pooled(detections, records, class_id, t))
                  for t in IOU_THRESHOLDS]
        instances = sum(o["class_id"] == class_id for r in records for o in r["objects"])
        per_class[name] = {"ap50": values[0], "ap50_95": float(np.mean(values)),
                           "instances": instances}
    return {"per_class": per_class,
            "map50": float(np.nanmean([v["ap50"] for v in per_class.values()])),
            "map50_95": float(np.nanmean([v["ap50_95"] for v in per_class.values()]))}


def precision_recall(detections, records, threshold, iou_threshold=0.5):
    """Precision, recall and counts for detections scoring at least threshold."""
    true_positives = false_positives = total = 0
    for class_id in range(1, len(cad.PART_NAMES) + 1):
        scores, hits, count = _pooled(detections, records, class_id, iou_threshold)
        keep = scores >= threshold
        true_positives += int(hits[keep].sum())
        false_positives += int((~hits[keep]).sum())
        total += count
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(total, 1)
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "true_positives": true_positives, "false_positives": false_positives,
            "false_negatives": total - true_positives}


def best_threshold(detections, records):
    """Score threshold with the highest F1. Ties go to the middle of the range."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1 = np.array([precision_recall(detections, records, t)["f1"] for t in grid])
    best = grid[f1 >= f1.max() - 1e-12]
    return float(best[len(best) // 2])


def distractor_false_positives(detections, records, threshold):
    """Detections lying mostly on a distractor that match no target.

    A detection counts when more than half of its box is inside a distractor
    box and its IoU with every target (labeled or ignored) is below 0.5.
    """
    count = fooled = distractors = total = 0
    for (boxes, scores, _), record in zip(detections, records):
        boxes = boxes[scores >= threshold]
        regions = [edge_box(d["bbox"]) for d in record["distractors"]]
        targets = [edge_box(o["bbox"]) for o in record["objects"] + record["ignored"]]
        on_distractor = coverage(boxes, regions) > 0.5
        no_target = box_iou(boxes, targets).max(1, initial=0.0) < 0.5
        false = on_distractor & no_target[:, None]
        count += int(false.any(1).sum())
        fooled += int(false.any(0).sum())
        distractors += len(regions)
        total += len(boxes)
    return {"distractors": distractors, "false_positive_detections": count,
            "fooled_distractors": fooled, "rate_per_distractor": fooled / max(distractors, 1),
            "share_of_detections": count / max(total, 1), "detections": total}
