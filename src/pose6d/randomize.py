"""Domain randomization of appearance, lighting and camera extrinsics."""
import numpy as np
from scipy.ndimage import gaussian_filter

from . import geometry

# Industrial colors with (specular, shininess): matte paints and metals.
PART_FINISHES = (
    ((0.62, 0.64, 0.67), 0.8, 0.7),   # steel
    ((0.78, 0.79, 0.80), 0.6, 0.5),   # aluminium
    ((0.27, 0.29, 0.32), 0.7, 0.6),   # gunmetal
    ((0.16, 0.32, 0.55), 0.3, 0.3),   # machine blue
    ((0.82, 0.64, 0.12), 0.2, 0.2),   # safety yellow
    ((0.50, 0.51, 0.50), 0.05, 0.1),  # matte gray
    ((0.70, 0.55, 0.30), 0.7, 0.6),   # brass
)
TABLE_COLORS = ((0.30, 0.31, 0.33), (0.52, 0.52, 0.50), (0.42, 0.36, 0.28),
                (0.20, 0.23, 0.27))
TRAY_COLORS = ((0.45, 0.47, 0.48), (0.18, 0.27, 0.40), (0.62, 0.62, 0.58),
               (0.24, 0.25, 0.26), (0.34, 0.40, 0.36))


def noise_texture(shape, rng):
    """Grayscale surface pattern: blotches, grain and brushed streaks."""
    def layer(sigma, amplitude):
        field = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
        return amplitude * field / (field.std() + 1e-9)

    pattern = (layer((18, 18), rng.uniform(0.01, 0.06))
               + layer((0.7, 0.7), rng.uniform(0.01, 0.04))
               + layer((0.5, 14), rng.uniform(0.0, 0.05)))
    return np.clip(0.9 + pattern, 0.6, 1.0)


def _set_material(model, name, color, specular, shininess, rng):
    material = model.material(name).id
    color = np.clip(np.array(color) * rng.uniform(0.85, 1.12) + rng.uniform(-0.02, 0.02, 3), 0, 1)
    model.mat_rgba[material] = [*color, 1.0]
    model.mat_specular[material] = specular * rng.uniform(0.7, 1.2)
    model.mat_shininess[material] = shininess * rng.uniform(0.7, 1.2)

    texture = model.texture(name).id
    width, height = model.tex_width[texture], model.tex_height[texture]
    channels, start = model.tex_nchannel[texture], model.tex_adr[texture]
    pixels = np.round(255 * noise_texture((height, width), rng)).astype(np.uint8)
    model.tex_data[start:start + width * height * channels] = np.repeat(pixels.ravel(), channels)


def randomize_appearance(model, instances, rng):
    """Randomize all materials and textures. Call before creating a renderer."""
    for name, palette in (("table", TABLE_COLORS), ("tray", TRAY_COLORS), ("rim", TRAY_COLORS)):
        color = palette[rng.integers(len(palette))]
        _set_material(model, name, color, rng.uniform(0.05, 0.4), rng.uniform(0.1, 0.5), rng)
    finishes = rng.permutation(len(PART_FINISHES))
    for instance, k in zip(instances, finishes):
        _set_material(model, instance.body, *PART_FINISHES[k], rng)


def _direction(azimuth, elevation):
    return np.array([np.cos(elevation) * np.cos(azimuth),
                     np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def randomize_lighting(model, rng):
    """Randomize light directions, intensities and color temperature."""
    tint = 1 + rng.uniform(-0.08, 0.08, 3)
    ambient = rng.uniform(0.28, 0.48)
    model.vis.headlight.ambient[:] = ambient * tint
    model.vis.headlight.diffuse[:] = rng.uniform(0.05, 0.2) * tint
    model.vis.headlight.specular[:] = 0.1
    params = {"ambient": float(ambient)}
    for name, elevation, strength in (("key", (35, 80), (0.35, 0.65)),
                                      ("fill", (15, 60), (0.05, 0.22))):
        light = model.light(name).id
        source = _direction(rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(*elevation)))
        diffuse = rng.uniform(*strength)
        model.light_pos[light] = 1.5 * source
        model.light_dir[light] = -source
        model.light_diffuse[light] = np.clip(diffuse * tint, 0, 1)
        model.light_specular[light] = rng.uniform(0.15, 0.45)
        model.light_ambient[light] = 0
        params[name] = {"direction": (-source).tolist(), "diffuse": float(diffuse)}
    return params


def look_at(eye, target):
    """OpenCV camera pose in the world frame looking from eye to target."""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return geometry.pose_matrix(np.column_stack([right, down, forward]), eye)


def sample_camera(rng):
    """Jittered camera pose around the tray (OpenCV camera in world frame)."""
    azimuth = rng.uniform(0, 2 * np.pi)
    elevation = np.radians(rng.uniform(42, 72))
    distance = rng.uniform(0.36, 0.48)
    target = np.array([*rng.uniform(-0.025, 0.025, 2), rng.uniform(0.0, 0.025)])
    return look_at(target + distance * _direction(azimuth, elevation), target)
