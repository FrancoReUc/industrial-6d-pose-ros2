"""Evaluate the detector on the test split and benchmark every backend.

Accuracy and numerical parity are measured with each backend on all test
images. Latency is the batch-1 round trip of the network alone: a preprocessed
array in host memory goes in, the raw outputs come back to host memory.
Preprocessing and postprocessing are timed separately on the CPU.

TF32 is disabled for the whole process, so that every FP32 backend computes in
full FP32; NVIDIA libraries otherwise use it for convolutions on RTX GPUs.
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Read by cuDNN and TensorRT when they load, so it is set before any import.
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from pose6d import backends, detection_data, detection_metrics, detector  # noqa: E402

REFERENCE = "pytorch_cuda"
NAMES = {REFERENCE: "PyTorch CUDA (FP32)", "ort_cpu": "ONNX Runtime CPU (FP32)",
         "ort_cuda": "ONNX Runtime CUDA (FP32)", "ort_trt_fp32": "ORT TensorRT (FP32)",
         "ort_trt_fp16": "ORT TensorRT (FP16)"}


def parity(outputs, reference):
    """Largest absolute differences to the reference raw outputs."""
    heat = dist = score = 0.0
    for (h, d), (rh, rd) in zip(outputs, reference):
        heat = max(heat, float(np.abs(h - rh).max()))
        dist = max(dist, float(np.abs(d - rd).max()))
        score = max(score, float(np.abs(1 / (1 + np.exp(-h)) - 1 / (1 + np.exp(-rh))).max()))
    return {"max_abs_diff": max(heat, dist), "heatmap_logits": heat,
            "distances_stride_units": dist, "class_scores": score}


def benchmark(run, inputs, warmup, iterations):
    for i in range(warmup):
        run(inputs[i % len(inputs)])
    times = np.empty(iterations)
    for i in range(iterations):
        x = inputs[i % len(inputs)]
        start = time.perf_counter()
        run(x)
        times[i] = time.perf_counter() - start
    times *= 1000
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(times.mean()), "fps": float(1000 / np.median(times)),
            "iterations": iterations, "warmup": warmup}


def build_trt(model, x, cache, fp16):
    """Cold engine build with an empty cache, then a load from the cache."""
    shutil.rmtree(cache, ignore_errors=True)
    timings = {}
    for key in ("build_s", "cached_load_s"):
        start = time.perf_counter()
        session = backends.ort_session(model, backends.TRT, cache, fp16)
        backends.ort_runner(session)(x)
        timings[key] = time.perf_counter() - start
    return session, timings


def environment():
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "onnxruntime": ort.__version__, "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "tf32": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "parts2d")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints" / "detector_best.pt")
    parser.add_argument("--onnx", type=Path, default=ROOT / "outputs" / "onnx" / "detector.onnx")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "trt")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs" / "detector_metrics.json")
    args = parser.parse_args()

    images, records = detection_data.load_split(args.data / "test")
    val_images, val_records = detection_data.load_split(args.data / "val")
    inputs = [detector.preprocess(image) for image in images]
    reference_run = backends.torch_runner(args.checkpoint)

    # The operating threshold is chosen on validation data only.
    val_detections = []
    for image in val_images:
        heat, dist = reference_run(detector.preprocess(image))
        val_detections.append(detector.decode(heat[0], dist[0]))
    threshold = detection_metrics.best_threshold(val_detections, val_records)
    print(f"operating threshold from validation: {threshold:.2f}")

    results, reference = {}, None
    for key, label in NAMES.items():
        entry = {"name": label}
        if key == REFERENCE:
            run = reference_run
        elif key.startswith("ort_trt"):
            fp16 = key.endswith("fp16")
            cache = args.cache / key
            session, entry["trt_engine"] = build_trt(args.onnx, inputs[0], cache, fp16)
            run = backends.ort_runner(session)
            entry["nodes_by_provider"] = backends.node_providers(
                args.onnx, backends.TRT, inputs[0], args.cache / "profiles", cache, fp16)
        else:
            provider = backends.CPU if key == "ort_cpu" else backends.CUDA
            run = backends.ort_runner(backends.ort_session(args.onnx, provider))
            entry["nodes_by_provider"] = backends.node_providers(
                args.onnx, provider, inputs[0], args.cache / "profiles")

        outputs = [run(x) for x in inputs]
        detections = [detector.decode(h[0], d[0]) for h, d in outputs]
        if reference is None:
            reference = outputs
            reference_detections = detections
        entry["parity"] = parity(outputs, reference)
        entry["accuracy"] = detection_metrics.evaluate_ap(detections, records)
        entry["operating_point"] = detection_metrics.precision_recall(detections, records,
                                                                      threshold)
        entry["distractors"] = detection_metrics.distractor_false_positives(
            detections, records, threshold)
        entry["latency"] = benchmark(run, inputs[:32], args.warmup, args.iterations)
        results[key] = entry
        print(f"{label}: mAP50 {entry['accuracy']['map50']:.4f}, "
              f"mAP50-95 {entry['accuracy']['map50_95']:.4f}, "
              f"max diff {entry['parity']['max_abs_diff']:.2e}, "
              f"median {entry['latency']['median_ms']:.2f} ms, "
              f"p95 {entry['latency']['p95_ms']:.2f} ms")

    base = results[REFERENCE]
    for entry in results.values():
        entry["parity"]["map50_difference"] = (entry["accuracy"]["map50"]
                                               - base["accuracy"]["map50"])
        entry["parity"]["map50_95_difference"] = (entry["accuracy"]["map50_95"]
                                                  - base["accuracy"]["map50_95"])

    host = {}
    heat, dist = reference[0]
    for name, function, argument in (
            ("preprocess", detector.preprocess, list(images[:32])),
            ("postprocess", lambda o: detector.decode(o[0][0], o[1][0], threshold),
             reference[:32])):
        host[name] = benchmark(function, argument, 10, args.iterations)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = detector.load_checkpoint(args.checkpoint)
    report = {
        "environment": environment(),
        "model": {"input_shape": [1, 3, detector.HEIGHT, detector.WIDTH],
                  "stride": detector.STRIDE, "opset": 17,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "onnx_bytes": args.onnx.stat().st_size, "epoch": checkpoint["epoch"],
                  "val_map50": checkpoint["val_map50"],
                  "val_map50_95": checkpoint["val_map50_95"]},
        "dataset": {"test_images": len(records),
                    "test_objects": sum(len(r["objects"]) for r in records),
                    "test_distractors": sum(len(r["distractors"]) for r in records)},
        "timing_scope": "batch 1, network only, host array in to host arrays out",
        "accuracy": base["accuracy"],
        "operating_point": base["operating_point"],
        "operating_point_per_iou75": detection_metrics.precision_recall(
            reference_detections, records, threshold, 0.75),
        "distractors": base["distractors"],
        "backends": results,
        "host_processing": host,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
