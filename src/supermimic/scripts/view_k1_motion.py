"""Replay a converted K1 clip in the browser. No physics: the robot is posed frame by frame."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import tyro
from mjlab.entity import Entity
from mjlab.tasks.tracking.mdp.commands import load_clip
from mjviser import Viewer

from supermimic.assets.booster_k1 import get_k1_robot_cfg


def main(motion_file: Path) -> None:
  clip = load_clip(str(motion_file))
  qpos = np.hstack([clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"]])

  spec = Entity(get_k1_robot_cfg()).spec
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05)
  )
  spec.option.timestep = 1.0 / float(clip["fps"].item())
  model = spec.compile()
  data = mujoco.MjData(model)

  frame = 0

  def show(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    data.qpos[:] = qpos[frame]
    data.time = frame * model.opt.timestep
    mujoco.mj_forward(model, data)

  def step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    nonlocal frame
    frame = (frame + 1) % len(qpos)
    show(model, data)

  def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    nonlocal frame
    frame = 0
    show(model, data)

  show(model, data)
  Viewer(model, data, step_fn=step, reset_fn=reset).run()


if __name__ == "__main__":
  tyro.cli(main)
