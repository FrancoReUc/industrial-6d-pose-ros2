# Industrial 6D pose estimation: synthetic scene generator

The goal of this project is 6D pose estimation of industrial parts from RGB-D
images, to be integrated with ROS 2. The current stages are a self-contained
generator of synthetic cluttered scenes with exact ground truth, built on
procedural CAD models and MuJoCo, and a lightweight 2D part detector that runs
on PyTorch, ONNX Runtime and TensorRT.

![Preview of four randomized scenes](outputs/scene_preview.png)

## Parts

| Part | Description | Diameter | Symmetry |
|------|-------------|----------|----------|
| `l_bracket` | Base plate with a round hole and a partial-width upright | 109.7 mm | none |
| `flanged_collar` | Stepped bushing with a bore keyway and a flange flat | 75.6 mm | none |
| `t_slot_block` | T-shaped block with an offset stem and a corner notch | 98.1 mm | none |
| `hex_nut` | Hexagonal nut with a round bore | 63.9 mm | D6, 12 rotations (use ADD-S) |

The meshes in `assets/meshes/` are the single source for both physics and
reference CAD. MuJoCo collides meshes as convex hulls, so every part also has
convex pieces in `assets/meshes/collision/` that tile it exactly.

## Generator

`pose6d.generator.generate_frame(seed)` drops 2 to 4 parts and 1 or 2
distractors into a tray, waits for them to settle, randomizes materials,
textures, lights and camera pose, and returns:

- RGB (640x480, with Gaussian noise)
- depth in float32 meters (noisy, 0 marks missing pixels) and noise-free depth
- instance mask and the unoccluded silhouette of every part
- intrinsics `K` and the camera pose
- per visible part: class, 2D box, visibility, occlusion, truncation and
  `T_cam_obj`

`save_frame(frame, directory)` writes `rgb.png`, `mask.png`, `depth.npy` and
`labels.json`. The same seed reproduces the same frame on the same machine.

### Conventions

- Units are meters. Each part frame is centered on its bounding box.
- The camera frame follows OpenCV: x right, y down, z forward. MuJoCo cameras
  look along -z with y up, so `R_cv = R_mujoco @ diag(1, -1, -1)`.
- Integer pixel coordinates are pixel centers: `cx = 319.5`, `cy = 239.5`.
- Boxes are `[u_min, v_min, u_max, v_max]`, inclusive, around visible pixels.
- Visibility is the visible pixel count divided by the pixel count of the part
  rendered alone. Parts below 0.15 visibility or 80 pixels get no label.

Ground truth is checked by rasterizing each CAD mesh at its labeled pose,
independently of the renderer, and comparing silhouette and depth.

## Usage

Requires Python 3.12 with `mujoco`, `numpy`, `scipy`, `opencv-python-headless`,
`pillow` and `pytest`, and a GPU with EGL.

```bash
source scripts/env.sh
python scripts/preview_scenes.py   # writes outputs/scene_preview.png
python -m pytest
python scripts/export_meshes.py    # only after changing part geometry
```

## Phase 2: 2D part detector

An anchor-free single-stage detector finds the four parts in RGB images and is
deployed from one static ONNX graph.

### Dataset

`scripts/generate_dataset.py` renders the scenes in a single process (about one
per second, 40 minutes in total) into `datasets/parts2d/`, which is not tracked.
Interrupted runs resume where they stopped.

| Split | Seeds | Images |
|-------|-------|--------|
| train | 0 to 1999 | 2000 |
| val | 10000 to 10249 | 250 |
| test | 20000 to 20199 | 200 (599 labeled parts, 291 distractors) |

Each record holds the part boxes with class and visibility, the distractor
boxes, and the boxes of parts too occluded to be labeled. The last are ignored
in training and evaluation.

### Architecture

- ImageNet-pretrained ResNet18, top-down FPN with 96 channels and one dense head
  at stride 4; 11.8 million parameters, 47 MB as ONNX.
- Outputs per cell: one heatmap logit per class and the distances from the cell
  center to the four box sides.
- Fixed 1x3x480x640 input in [0, 1] (normalization is inside the graph), ONNX
  opset 17, nearest upsampling with constant scales.
- Peak extraction and per-class NMS run in numpy, outside the graph.

### Training

`scripts/train_detector.py` uses a penalty-reduced focal loss on the heatmap, a
GIoU loss on the boxes, AdamW with a cosine schedule, an exponential moving
average of the weights and bfloat16 autocast. Augmentation runs on the GPU:
scale, shift, flips, color jitter, blur and noise. 80 epochs at batch size 16
take about 21 minutes on an RTX 4070 SUPER. The checkpoint with the best
validation mAP@0.5:0.95 is exported to `outputs/onnx/detector.onnx`.

### Accuracy on the held-out test split

| Class | AP@0.5 | AP@0.5:0.95 |
|-------|--------|-------------|
| `l_bracket` | 0.990 | 0.913 |
| `flanged_collar` | 1.000 | 0.961 |
| `t_slot_block` | 0.994 | 0.915 |
| `hex_nut` | 0.989 | 0.904 |
| **mean** | **0.993** | **0.923** |

At the score threshold of 0.46, chosen for best F1 on the validation split:
precision 0.992 and recall 0.978 at IoU 0.5 (586 true positives, 5 false
positives, 13 missed parts). 2 of 291 distractors (0.69 %) are detected as a
part. A distractor counts as detected when a box lies more than half inside it
and has IoU below 0.5 with every part.

![Detections on four test scenes](outputs/detector_preview.png)

The preview shows the first four test scenes with two visible distractors and at
least three labeled parts.

### Latency

Batch 1 on an RTX 4070 SUPER, 500 timed runs after 50 warmup runs. The timed
region is the network alone, from a preprocessed array in host memory to the raw
outputs in host memory. Differences are maximum absolute differences of the raw
outputs from PyTorch over all 200 test images.

| Backend | Median ms | p95 ms | FPS | Max difference | mAP@0.5:0.95 |
|---------|-----------|--------|-----|----------------|--------------|
| PyTorch CUDA, FP32 | 3.43 | 4.13 | 292 | reference | 0.9233 |
| ONNX Runtime CPU, FP32 | 46.20 | 60.88 | 22 | 1.0e-4 | 0.9233 |
| ONNX Runtime CUDA, FP32 | 3.40 | 4.13 | 294 | 1.1e-4 | 0.9233 |
| ONNX Runtime TensorRT, FP32 | 2.54 | 3.02 | 394 | 1.1e-4 | 0.9233 |
| ONNX Runtime TensorRT, FP16 | 1.37 | 1.73 | 729 | 0.53 | 0.9231 |

- FPS is 1000 divided by the median.
- The FP16 difference is in box distances, in units of the 4 pixel stride; class
  scores differ by at most 0.010.
- Preprocessing takes 0.34 ms and postprocessing 0.87 ms (CPU medians) on top of
  the network.
- Building the TensorRT engine takes 14.0 s (FP32) and 24.4 s (FP16); loading
  it from the cache in `.cache/trt/` takes 0.15 s. Both include one inference.
- NVIDIA libraries use TF32 convolutions by default on RTX GPUs, which shifts raw
  outputs by up to about 0.07. The evaluation sets `NVIDIA_TF32_OVERRIDE=0` so
  that the FP32 rows are true FP32.
- The CPU figures were measured on a desktop machine with other processes
  running, so treat them as indicative.

![Per-class AP and latency per backend](outputs/detector_benchmark.png)

The full numbers are in `outputs/detector_metrics.json`.

### Reproducing

Additionally requires `torch`, `torchvision`, `onnx`, `onnxruntime-gpu`,
TensorRT and `matplotlib`. The first training run downloads the ResNet18 weights.

```bash
source scripts/env.sh
python scripts/generate_dataset.py
python scripts/train_detector.py
python scripts/eval_detector.py
python scripts/plot_detector.py
```

## Limitations

- Each part appears at most once per scene.
- Distractors appear in the instance mask but have no labels.
- Parts are simple prismatic shapes without chamfers, fillets or threads.
- Textures and lighting are procedural; there are no photographic backgrounds,
  motion blur or lens distortion.
- The depth noise model is generic and not fitted to a specific sensor.
- Single-threaded generation, about one frame per second.
- The detector is trained and tested on the same synthetic distribution, with the
  same three distractor shapes; accuracy on real images is unmeasured.
- No pose estimation network or ROS 2 nodes yet.
