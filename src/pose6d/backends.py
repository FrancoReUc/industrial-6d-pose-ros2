"""Inference backends with one call signature.

Every runner maps a float32 (1, 3, H, W) array in host memory to the two raw
network outputs as numpy arrays in host memory, and returns only when the
computation has finished.
"""
import json
from pathlib import Path

import numpy as np
import torch

from . import detector

TRT = "TensorrtExecutionProvider"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def torch_runner(checkpoint):
    """PyTorch on CUDA in full FP32: TF32, on by default on RTX GPUs, is disabled."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = detector.load_checkpoint(checkpoint, "cuda")

    @torch.inference_mode()
    def run(x):
        outputs = model(torch.from_numpy(x).cuda())
        results = tuple(o.cpu().numpy() for o in outputs)
        torch.cuda.synchronize()
        return results

    return run


def ort_session(path, provider, cache=None, fp16=False, profile_prefix=None):
    """ONNX Runtime session that fails instead of silently using another provider."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    if profile_prefix:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    providers = [provider]
    if provider == TRT:
        Path(cache).mkdir(parents=True, exist_ok=True)
        providers = [(TRT, {"device_id": 0, "trt_fp16_enable": fp16,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": str(cache)}), CPU]
    elif provider == CUDA:
        providers = [(CUDA, {"device_id": 0, "use_tf32": 0}), CPU]
    session = ort.InferenceSession(str(path), options, providers=providers)
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"{provider} is not active: {session.get_providers()}")
    return session


def ort_runner(session):
    def run(x):
        return tuple(session.run(list(detector.OUTPUT_NAMES), {"image": x}))

    return run


def node_providers(path, provider, x, work, cache=None, fp16=False):
    """Number of executed graph nodes per execution provider, from a profile."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    session = ort_session(path, provider, cache, fp16, profile_prefix=work / "profile")
    ort_runner(session)(np.ascontiguousarray(x))
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text())
    profile.unlink()
    counts = {}
    for event in events:
        used = event.get("args", {}).get("provider")
        if event.get("cat") == "Node" and used:
            counts[used] = counts.get(used, 0) + 1
    return counts
