# Industrial 6D pose estimation with ROS 2

6D pose estimation of industrial parts from RGB-D images, from synthetic data to
ROS 2 nodes. The project has four stages:

1. **Scene generator**: cluttered tray scenes with exact ground truth, built on
   procedural CAD models and MuJoCo.
2. **2D detector**: a lightweight part detector that runs on PyTorch, ONNX
   Runtime and TensorRT.
3. **6D pose estimation**: a point cloud pipeline that registers the CAD model of
   every detected part to the depth image.
4. **ROS 2 Jazzy integration**: camera topics in; poses, TF frames, RViz2
   markers and an overlay image out.

![6D pose estimation on held-out test scenes](outputs/pose6d_demo.gif)

| Result on held-out synthetic test scenes | Value |
|------------------------------------------|-------|
| Detector mAP@0.5:0.95 (200 images) | 0.923 |
| Detector network latency, TensorRT FP32 | 2.54 ms |
| ADD(-S) below 10 % of diameter (100 scenes, 301 parts) | 91.7 % |
| Median time per frame, deterministic pose estimation | 4.19 s |

## Contents

- [Pipeline](#pipeline)
- [Setup](#setup)
- [Parts](#parts)
- [Synthetic scene generator](#synthetic-scene-generator)
- [2D part detector](#2d-part-detector)
- [6D pose estimation](#6d-pose-estimation)
- [ROS 2 integration](#ros-2-integration)
- [Tests](#tests)
- [Limitations](#limitations)

## Pipeline

```
CAD meshes --> MuJoCo scene generator --> RGB, noisy depth, K, ground truth
                                               |
            RGB --> ONNX detector --> boxes ---+
                                               v
          depth --> tray plane, segmentation, FPFH + RANSAC, ICP, verification
                                               |
                                               v
                      6D poses --> ROS 2 topics, TF frames, RViz2 markers
```

| Path | Content |
|------|---------|
| `src/pose6d/` | library: generator, detector, pose estimator, metrics |
| `scripts/` | dataset, training, evaluation, plots, end-to-end check |
| `ros2_ws/src/pose6d_ros2/` | ROS 2 package with the two nodes and the launch file |
| `assets/meshes/` | CAD and collision meshes |
| `outputs/` | detector model, metrics and figures |
| `tests/` | pytest suite |

## Setup

- Python 3.12 environment with `mujoco`, `numpy`, `scipy`,
  `opencv-python-headless`, `pillow`, `pytest`, `torch`, `torchvision`, `onnx`,
  `onnxruntime-gpu`, TensorRT, `open3d` and `matplotlib`
- NVIDIA GPU with EGL
- ROS 2 Jazzy and `colcon`, for the fourth stage only

`scripts/env.sh` sets the rendering and GPU library variables. It expects the
environment in `~/miniforge3/envs/pose6d_ros2`; set `POSE6D_PREFIX` for another
location. Source it in every shell.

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

## Synthetic scene generator

![Preview of four randomized scenes](outputs/scene_preview.png)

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

To preview scenes or rebuild the meshes:

```bash
source scripts/env.sh
python scripts/preview_scenes.py   # writes outputs/scene_preview.png
python scripts/export_meshes.py    # only after changing part geometry
```

## 2D part detector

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

The first training run downloads the ResNet18 weights.

```bash
source scripts/env.sh
python scripts/generate_dataset.py
python scripts/train_detector.py
python scripts/eval_detector.py
python scripts/plot_detector.py
```

## 6D pose estimation

`pose6d.pose_estimator.PoseEstimator` takes RGB, noisy depth and `K` and returns
`T_cam_obj` for every detected part, with ICP fitness, inlier RMSE and per-stage
timing. It uses no ground truth.

```python
from pose6d.pose_estimator import PoseEstimator

estimator = PoseEstimator()  # TensorRT, then CUDA, then CPU for the detector
poses, timing = estimator.estimate(rgb, depth, K)
```

### Pipeline

1. The ONNX detector proposes boxes at score threshold 0.46.
2. A tray plane is fitted to the depth image with RANSAC. In each box, points
   near or below it are dropped, followed by statistical outlier removal and
   DBSCAN; the cluster nearest the box center is kept.
3. Open3D FPFH features are matched against the CAD cloud: 12 seeded RANSAC runs
   over three feature radii (12, 20 and 30 mm) and one fast global registration.
4. The best hypotheses are refined with point-to-plane ICP at 10, 4 and 2 mm.
   Rotated variants of the two best (about the part axes) are screened with a
   short ICP and the most promising are refined too.
5. The CAD mesh is ray cast at each pose and compared with the observed depth.
   The pose that explains the most pixels with the fewest free-space violations,
   without sinking below the tray, wins.

Registration runs from the scene cluster to the model, because every observed
point has a counterpart on the model but not the reverse.

### Benchmark

100 held-out test scenes (seeds 20000 to 20099) with 301 labeled parts. Settings
were chosen on validation seeds 10000 to 10029. A part passes if its ADD (ADD-S
for `hex_nut`) is below the given fraction of its diameter. Missed detections
count as failures.

- **coarse**: the best FPFH + RANSAC (or FGR) hypothesis, no ICP
- **single**: point-to-plane ICP from that one hypothesis
- **full**: the whole pipeline

| Part | Parts | Coarse @10% | Single @10% | Full @10% | Coarse @5% | Single @5% | Full @5% |
|------|-------|-------------|-------------|-----------|------------|------------|----------|
| `l_bracket` | 77 | 49.4 % | 62.3 % | 87.0 % | 24.7 % | 57.1 % | 85.7 % |
| `flanged_collar` | 76 | 35.5 % | 44.7 % | 85.5 % | 15.8 % | 40.8 % | 80.3 % |
| `t_slot_block` | 76 | 68.4 % | 72.4 % | 94.7 % | 43.4 % | 71.1 % | 93.4 % |
| `hex_nut` | 72 | 98.6 % | 98.6 % | 100.0 % | 95.8 % | 98.6 % | 98.6 % |
| **all** | **301** | **62.5 %** | **69.1 %** | **91.7 %** | **44.2 %** | **66.4 %** | **89.4 %** |

| All parts, detected only | Coarse | Single | Full |
|--------------------------|--------|--------|------|
| Median translation error | 3.31 mm | 0.14 mm | 0.08 mm |
| Median rotation error | 11.26 deg | 0.26 deg | 0.18 deg |
| ADD(-S) below 10 % | 63.3 % | 70.0 % | 92.9 % |

- ICP alone makes accurate poses more precise (@5% rises from 44.2 % to 66.4 %)
  but cannot recover a wrong coarse rotation. Most of the gain at 10 % comes from
  refining several hypotheses and verifying them against the depth image.
- Rotation errors account for the symmetry of `hex_nut`.
- Of the 25 failures at 10 %, 4 are missed detections and 21 are wrong poses.
  3 detections matched no labeled part.
- ADD-S for all parts, the more lenient metric, is 97.3 % at 10 % and 95.3 % at
  5 % with the full pipeline.
- With ground-truth boxes instead of detections the full pipeline reaches
  89.0 %, so the detector is not what limits accuracy here. The difference comes
  from the points each box admits.
- The depth noise is independent per pixel, which averages out in ICP. Expect
  larger errors than these with a real sensor.

![Pass rates, translation errors and stage latency](outputs/pose6d_benchmark.png)

### Latency

Medians over the 100 scenes on an RTX 4070 SUPER and a 24-thread CPU. Only the
detector runs on the GPU.

| Stage | Scope | Deterministic (default) |
|-------|-------|-------------------------|
| Detector with pre- and postprocessing | frame | 4.4 ms |
| Tray plane | frame | 4.1 ms |
| Segmentation | part | 11 ms |
| Global registration and hypothesis verification | part | 742 ms |
| ICP, rotated variants and selection | part | 719 ms |
| **Whole frame** (p95 6.9 s) | frame | **4.19 s** |

Open3D repeats exactly only on one thread, so each part is processed that way.
`Config(deterministic=False)` uses all threads: in one run over the same scenes
the median frame took 1.21 s (p95 1.77 s) with 92.0 % passing at 10 %, but
results then differ slightly between runs.

![Estimated poses and 3D alignment](outputs/pose6d_preview.png)

The preview shows the first four test scenes with at least three labeled parts,
including their failures. The full results per part are in
`outputs/pose6d_metrics.json`.

### Reproducing

```bash
source scripts/env.sh
python scripts/eval_pose6d.py
python scripts/plot_pose6d.py
```

## ROS 2 integration

The package `ros2_ws/src/pose6d_ros2` wraps the estimator. It imports the
`pose6d` library from `src/`; nothing is copied. Images are converted to NumPy
directly, without `cv_bridge`.

### Build and launch

```bash
source scripts/env.sh
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch pose6d_ros2 pose6d_demo.launch.py
```

Sourcing `install/setup.bash` puts both `pose6d` and `pose6d_ros2` on the Python
path. `colcon` runs on the system Python, so the launch file starts the nodes
with the interpreter in `POSE6D_PYTHON`, set by `scripts/env.sh`. To start a
node by hand, name it too:

```bash
ros2 run --prefix "$POSE6D_PYTHON" pose6d_ros2 pose6d_node
```

For RViz2, set the fixed frame to `camera_optical_frame` and add a MarkerArray
display for `/pose6d/markers`, an Image display for `/pose6d/debug_image` and a
TF display.

### Nodes

- `scene_publisher_node` renders synthetic scenes and publishes them as a
  camera, one every `period` seconds. It waits for a subscriber before the first.
- `pose6d_node` synchronizes RGB, depth and camera info by stamp, runs the
  detector and the pose estimator and publishes the results.

### Topics

| Topic | Type | Content |
|-------|------|---------|
| `/camera/color/image_raw` | `sensor_msgs/Image` | `rgb8` |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` | `32FC1`, meters, 0 is missing |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | intrinsics |
| `/scene/info` | `std_msgs/String` | JSON: scene seed and stamp |
| `/pose6d/poses` | `geometry_msgs/PoseArray` | part poses in the camera frame |
| `/pose6d/detections` | `std_msgs/String` | JSON: see below |
| `/pose6d/markers` | `visualization_msgs/MarkerArray` | CAD wireframe, axes and label per pose |
| `/pose6d/debug_image` | `sensor_msgs/Image` | `rgb8` overlay of the estimates |

- All messages of a frame carry the stamp of its images and the frame
  `camera_optical_frame` (x right, y down, z forward).
- `/pose6d/detections` holds `stamp_ns`, `classes`, `scores`, `tf_frames`,
  `provider` and `compute_ms`. The three lists are in the order of the poses, so
  this is how a subscriber tells which pose is which part.
- The topics are reliable and transient local, so a late subscriber can get the
  latest frame. To receive it, a subscriber must ask for transient local too.

### TF frames

Each pose is broadcast from `camera_optical_frame` to `<class_name>_<index>`, for
example `hex_nut_2`, where the index is the position in the pose array. The index
is not a track: the same name can mean another physical part in the next frame,
and frames of earlier scenes stay in TF buffers until they expire.

### Parameters

Each is also a launch argument, except `min_subscribers`.

| Node | Parameter | Default | Meaning |
|------|-----------|---------|---------|
| publisher | `seeds` | 20000 to 20004 | scene seeds |
| publisher | `period` | 8.0 | seconds between scenes |
| publisher | `loop` | true | start over after the last seed |
| publisher | `min_subscribers` | 1 | RGB subscribers to wait for |
| estimator | `onnx_path` | empty: `outputs/onnx/detector.onnx` | detector model |
| estimator | `score_threshold` | 0.46 | detector operating threshold |
| estimator | `provider` | empty: TensorRT, CUDA, CPU | `tensorrt`, `cuda` or `cpu` |
| estimator | `deterministic` | true | repeatable single-thread registration |

The launch argument `python` overrides the interpreter. Example:

```bash
ros2 launch pose6d_ros2 pose6d_demo.launch.py seeds:="[20005, 20006]" deterministic:=false
```

### End-to-end verification

`scripts/verify_ros2_e2e.py` builds the workspace, launches both nodes on a
local-only ROS domain and checks what a subscriber receives. It sources the
environment itself.

```bash
python scripts/verify_ros2_e2e.py
```

Measured on test seeds 20000 to 20004 with default parameters, on the same
RTX 4070 SUPER:

| Check | Result |
|-------|--------|
| Ground-truth parts, poses received | 16, 16 |
| TF transforms matching their pose | 16 of 16 |
| Markers verified (wireframe, axes, label) | 48 of 48 |
| ADD(-S) below 10 % of diameter | 13 of 16 (81.2 %) |
| Detector provider | TensorRT |
| Median latency, image stamp to pose reception | 6.17 s |
| Median estimator time | 6.16 s |

The five scenes are a functional check, not a second benchmark: the pass rate
over 100 scenes is the 91.7 % above. Their frames took between 1.2 and 7.8 s,
and almost all of the latency is pose estimation. The script also checks that the
quaternions are unit length and that no process of the launch is left running.
The full record is in `outputs/ros2_e2e_metrics.json`.

![Overlays received from the ROS 2 debug image topic](outputs/ros2_e2e_preview.png)

## Tests

```bash
source scripts/env.sh
python -m pytest
```

The suite works with and without ROS 2 sourced. The end-to-end test takes about
a minute and is skipped if ROS 2 Jazzy or `colcon` is not installed.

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
- Pose estimation is geometric, needs the CAD model of each part and has only
  been measured on synthetic depth with the noise model above.
- Most pose failures are rotations that fit the visible surface almost as well
  as the true one.
- With deterministic registration a frame takes several seconds, which is too
  slow for closed-loop control.
- The ROS 2 nodes have only been run on the synthetic publisher, not on a real
  camera. They expect depth registered to the color image, in meters as `32FC1`,
  and ignore lens distortion.
- With default settings a frame takes up to several seconds. Images that arrive
  meanwhile are dropped except the newest, and results refer to the scene as it
  was at the image stamp.
- There is no tracking between frames.

**Keywords:** 6D pose estimation, RGB-D, industrial parts, bin picking, point
cloud registration, FPFH, RANSAC, ICP, synthetic data, ONNX, TensorRT, ROS 2
Jazzy.
