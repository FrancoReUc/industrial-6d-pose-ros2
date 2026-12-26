"""MuJoCo cluttered tray scene: model construction and physics settling."""
from dataclasses import dataclass

import mujoco
import numpy as np

from . import cad

WIDTH, HEIGHT, FOVY = 640, 480, 45.0
TRAY_HALF = 0.16
DISTRACTOR_KINDS = ("box", "cylinder", "sphere")
_ENV_MATERIALS = ("table", "tray", "rim")


@dataclass
class Instance:
    """One free object in the scene. Distractors have is_target False."""

    name: str
    is_target: bool
    body: str
    geom: str
    instance_id: int


def _asset_xml(part_names, material_names):
    lines = []
    for name in part_names:
        part = cad.load_part(name)
        lines.append(f'<mesh name="{name}" file="{part.mesh_path}"/>')
        lines += [f'<mesh name="{p.stem}" file="{p}"/>' for p in part.collision_paths]
    for name in material_names:
        kind = "2d" if name in _ENV_MATERIALS else "cube"
        size = 'width="512" height="512"' if kind == "2d" else 'width="128" height="128"'
        lines.append(f'<texture name="{name}" type="{kind}" builtin="flat" '
                     f'rgb1="1 1 1" rgb2="1 1 1" {size}/>')
        lines.append(f'<material name="{name}" texture="{name}"/>')
    return "\n".join(lines)


def _object_xml(instance, distractor):
    body = [f'<body name="{instance.body}"><freejoint/>']
    physics = 'friction="0.8 0.02 0.002" condim="6"'
    if instance.is_target:
        body.append(f'<geom name="{instance.geom}" type="mesh" mesh="{instance.name}" '
                    f'material="{instance.body}" group="2" contype="0" conaffinity="0" mass="0"/>')
        body += [f'<geom type="mesh" mesh="{p.stem}" group="3" density="2700" {physics}/>'
                 for p in cad.load_part(instance.name).collision_paths]
    else:
        size = " ".join(f"{v:.5f}" for v in distractor)
        body.append(f'<geom name="{instance.geom}" type="{instance.name}" size="{size}" '
                    f'material="{instance.body}" group="2" density="1200" {physics}/>')
    body.append("</body>")
    return "".join(body)


def _tray_xml():
    wall, height = 0.006, 0.014
    walls = []
    for x, y, sx, sy in ((1, 0, wall, TRAY_HALF + 2 * wall), (-1, 0, wall, TRAY_HALF + 2 * wall),
                         (0, 1, TRAY_HALF, wall), (0, -1, TRAY_HALF, wall)):
        d = TRAY_HALF + wall
        walls.append(f'<geom type="box" pos="{x * d} {y * d} {height}" '
                     f'size="{sx} {sy} {height}" material="rim"/>')
    return "\n".join(walls)


def build_model(instances, distractor_sizes):
    """Compile the MuJoCo model for the given instances."""
    part_names = [i.name for i in instances if i.is_target]
    materials = [*_ENV_MATERIALS, *(i.body for i in instances)]
    objects = "\n".join(_object_xml(i, distractor_sizes.get(i.body)) for i in instances)
    xml = f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.002" cone="elliptic" integrator="implicitfast"/>
  <statistic extent="1" center="0 0 0"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="{FOVY}"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.02" zfar="10" shadowclip="0.6"/>
  </visual>
  <asset>
    {_asset_xml(part_names, materials)}
  </asset>
  <worldbody>
    <camera name="cam" fovy="{FOVY}"/>
    <light name="key" type="directional" castshadow="true"/>
    <light name="fill" type="directional" castshadow="false"/>
    <geom type="plane" size="{TRAY_HALF} {TRAY_HALF} 0.1" material="tray"/>
    <geom type="plane" pos="0 0 -0.004" size="2 2 0.1" material="table"
          contype="0" conaffinity="0"/>
    {_tray_xml()}
    {objects}
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _drop(model, data, instance, slot, rng):
    """Place one object at a random pose above the tray, at rest."""
    joint = model.body_jntadr[model.body(instance.body).id]
    qpos, qvel = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    quat = rng.normal(size=4)
    data.qpos[qpos:qpos + 3] = [*rng.uniform(-0.055, 0.055, 2), 0.07 + 0.075 * slot]
    data.qpos[qpos + 3:qpos + 7] = quat / np.linalg.norm(quat)
    data.qvel[qvel:qvel + 6] = 0


def _run_until_still(model, data, max_seconds=4.0):
    steps = int(max_seconds / model.opt.timestep)
    still = 0
    for _ in range(steps):
        mujoco.mj_step(model, data)
        still = still + 1 if np.abs(data.qvel).max() < 0.03 else 0
        if still >= 50:
            break


def _fell_off(data, instance):
    x, y, z = data.body(instance.body).xpos
    return max(abs(x), abs(y)) > TRAY_HALF or z < -0.001


def settle(model, instances, rng, max_redrops=3):
    """Drop all objects and simulate until they rest inside the tray.

    Objects that leave the tray are dropped again. Any still outside after
    max_redrops are discarded. Returns (data, kept instances).
    """
    data = mujoco.MjData(model)
    for slot, k in enumerate(rng.permutation(len(instances))):
        _drop(model, data, instances[k], slot, rng)
    _run_until_still(model, data)
    for _ in range(max_redrops):
        fallen = [i for i in instances if _fell_off(data, i)]
        if not fallen:
            break
        for slot, instance in enumerate(fallen):
            _drop(model, data, instance, slot + 1, rng)
        _run_until_still(model, data)
    kept = [i for i in instances if not _fell_off(data, i)]
    for instance in instances:
        if instance not in kept:
            model.geom(instance.geom).group = 4  # hidden from rendering
    mujoco.mj_forward(model, data)
    return data, kept
