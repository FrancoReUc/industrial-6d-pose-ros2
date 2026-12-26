"""Benchmark 6D pose estimation on held-out test scenes.

The estimator sees RGB, noisy depth, intrinsics and the boxes of the ONNX
detector. Ground truth is used only for scoring: detections are matched to
labeled parts of the same class at IoU 0.5 or more, and a part without a match
counts as a failure.

Three variants are scored on the same detections and hypotheses:
    coarse  best FPFH + RANSAC (or FGR) hypothesis, no ICP
    single  point-to-plane ICP from that one hypothesis
    full    ICP on several hypotheses and rotated variants, best one kept

A second pass with ground-truth boxes, for comparison only, shows how much the
detector costs. It is not a strict upper bound: the boxes change the depth
points that reach registration.
"""
import argparse
import dataclasses
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import open3d as o3d  # noqa: E402

from pose6d import cad, detection_data, detector, pose_metrics  # noqa: E402
from pose6d.generator import generate_frame  # noqa: E402
from pose6d.pose_estimator import Config, PoseEstimator, fit_plane  # noqa: E402

VARIANTS = {"coarse": "T_coarse", "single": "T_single", "full": "T_cam_obj"}
FRACTIONS = {"10": 0.10, "5": 0.05}


def match(results, truths):
    """One-to-one matching of predictions to labels by class and IoU >= 0.5.

    Returns, per label, the matched result or None. results must be sorted by
    decreasing detector score.
    """
    matched = [None] * len(truths)
    for result in results:
        best, best_iou = None, 0.5
        for i, truth in enumerate(truths):
            if matched[i] is not None or truth.name != result.name:
                continue
            iou = detector.box_iou(result.box, detection_data.edge_box(truth.bbox))[0, 0]
            if iou >= best_iou:
                best, best_iou = i, iou
        if best is not None:
            matched[best] = result
    return matched


def score_object(seed, truth, result):
    """Record of one labeled part: outcome and errors of every variant."""
    record = {"seed": seed, "name": truth.name, "visibility": round(truth.visibility, 3),
              "detected": result is not None, "failure": "", "variants": {}}
    if result is None:
        record["failure"] = "missed detection"
        return record
    record["timing_ms"] = result.timing
    if result.T_cam_obj is None:
        record["failure"] = result.failure
        return record
    for variant, attribute in VARIANTS.items():
        errors = pose_metrics.pose_errors(truth.name, getattr(result, attribute),
                                          truth.T_cam_obj)
        for key, fraction in FRACTIONS.items():
            errors[f"pass_{key}"] = pose_metrics.passes(truth.name, errors["add_s_metric"],
                                                        fraction)
            errors[f"pass_adds_{key}"] = pose_metrics.passes(truth.name, errors["adds"], fraction)
        record["variants"][variant] = errors
    record["fitness"] = result.fitness
    record["inlier_rmse_m"] = result.inlier_rmse
    record["verification"] = result.verification
    if not record["variants"]["full"]["pass_10"]:
        record["failure"] = "pose error"
    return record


def summarize(records):
    """Pass rates and errors of a set of labeled parts, per variant."""
    detected = [r for r in records if r["detected"]]
    summary = {"objects": len(records), "detected": len(detected),
               "failures": {kind: sum(r["failure"] == kind for r in records)
                            for kind in ("missed detection", "segmentation",
                                         "global registration", "pose error")}}
    for variant in VARIANTS:
        posed = [r["variants"][variant] for r in records if r["variants"]]
        entry = {}
        for key in ("10", "5", "adds_10", "adds_5"):
            passed = sum(e[f"pass_{key}"] for e in posed)
            # Over all labeled parts, and over the detected ones only.
            entry[f"pass_{key}"] = passed / max(len(records), 1)
            entry[f"pass_{key}_detected"] = passed / max(len(detected), 1)
        for name, field, scale in (("translation_mm", "translation_m", 1000),
                                   ("rotation_deg", "rotation_deg", 1),
                                   ("add_s_metric_mm", "add_s_metric", 1000)):
            values = np.array([e[field] for e in posed]) * scale
            entry[f"median_{name}"] = float(np.median(values)) if len(values) else None
            entry[f"p90_{name}"] = float(np.percentile(values, 90)) if len(values) else None
        summary[variant] = entry
    return summary


def report_of(records):
    return {"overall": summarize(records),
            "per_class": {name: summarize([r for r in records if r["name"] == name])
                          for name in cad.PART_NAMES}}


def statistics(values):
    values = np.asarray(values)
    return {"median_ms": float(np.median(values)), "mean_ms": float(values.mean()),
            "p95_ms": float(np.percentile(values, 95)), "count": len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-seed", type=int, default=20000)
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--skip-gt-boxes", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pose6d_metrics.json")
    args = parser.parse_args()

    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    estimator = PoseEstimator(Config())
    print(f"detector provider: {estimator.provider}", flush=True)

    records, oracle, frames = [], [], []
    false_positives = 0
    # One scene before the clock starts, so that no first-call cost is timed.
    warmup = generate_frame(args.first_seed)
    estimator.estimate(warmup.rgb, warmup.depth, warmup.K)

    for seed in range(args.first_seed, args.first_seed + args.scenes):
        frame = generate_frame(seed)
        start = time.perf_counter()
        results, timing = estimator.estimate(frame.rgb, frame.depth, frame.K)
        timing["total_ms"] = 1000 * (time.perf_counter() - start)
        frames.append(timing)
        matched = match(results, frame.objects)
        false_positives += len(results) - sum(m is not None for m in matched)
        records += [score_object(seed, t, m) for t, m in zip(frame.objects, matched)]

        if not args.skip_gt_boxes:
            plane = fit_plane(frame.depth, frame.K, estimator.config)
            for truth in frame.objects:
                result = estimator.estimate_box(
                    frame.depth, frame.K, detection_data.edge_box(truth.bbox),
                    truth.class_id, plane=plane)
                oracle.append(score_object(seed, truth, result))

        done = seed - args.first_seed + 1
        if done % 10 == 0:
            overall = summarize(records)
            print(f"{done} scenes, {overall['objects']} parts: coarse "
                  f"{overall['coarse']['pass_10']:.3f}, full {overall['full']['pass_10']:.3f}",
                  flush=True)

    latency = {key: statistics([f[key] for f in frames])
               for key in ("detection_ms", "plane_ms", "total_ms")}
    for key in ("segmentation_ms", "global_ms", "icp_ms"):
        latency[key] = statistics([r["timing_ms"][key] for r in records
                                   if key in r.get("timing_ms", {})])
    report = {
        "environment": {"python": platform.python_version(), "open3d": o3d.__version__,
                        "onnxruntime": ort.__version__, "cpu_count": os.cpu_count(),
                        "detector_provider": estimator.provider},
        "config": dataclasses.asdict(estimator.config),
        "dataset": {"seeds": [args.first_seed, args.first_seed + args.scenes - 1],
                    "scenes": args.scenes, "labeled_parts": len(records),
                    "unmatched_detections": false_positives},
        "metric": "ADD for asymmetric parts, ADD-S for hex_nut; pass_X is below X% of diameter",
        "latency_scope": "detection, plane and total are per frame; segmentation, global "
                         "(hypotheses and their verification) and icp are per part",
        "results": report_of(records),
        "ground_truth_boxes": None if args.skip_gt_boxes else report_of(oracle),
        "latency": latency,
        "objects": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    for name, entry in [("overall", report["results"]["overall"]),
                        *report["results"]["per_class"].items()]:
        print(f"{name:15s} n={entry['objects']:3d} detected={entry['detected']:3d} " + " ".join(
            f"| {v} @10 {entry[v]['pass_10']:.3f} @5 {entry[v]['pass_5']:.3f} "
            f"t {entry[v]['median_translation_mm']:.2f}mm r {entry[v]['median_rotation_deg']:.2f}deg"
            for v in VARIANTS))
    print(report["results"]["overall"]["failures"])
    print({k: round(v["median_ms"], 2) for k, v in latency.items()})
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
