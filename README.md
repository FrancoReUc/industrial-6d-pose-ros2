# Industrial 6D pose estimation: synthetic scene generator

The goal of this project is 6D pose estimation of industrial parts from RGB-D
images, to be integrated with ROS 2. The current stage is a self-contained
generator of synthetic cluttered scenes with exact ground truth, built on
procedural CAD models and MuJoCo.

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

## Limitations

- Each part appears at most once per scene.
- Distractors appear in the instance mask but have no labels.
- Parts are simple prismatic shapes without chamfers, fillets or threads.
- Textures and lighting are procedural; there are no photographic backgrounds,
  motion blur or lens distortion.
- The depth noise model is generic and not fitted to a specific sensor.
- Single-threaded generation, about one frame per second.
- No pose estimation network or ROS 2 nodes yet.
