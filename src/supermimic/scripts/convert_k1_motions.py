"""Convert the K1 clips from scripts/download_motions.sh to mjlab motion files.

Writes one ``.npz`` per clip and prints how well each clip fits the K1 model.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
import torch
import tyro
from mjlab.entity import Entity
from mjlab.scripts.csv_to_npz import MotionLoader

from supermimic.assets.booster_k1 import get_k1_robot_cfg

OUTPUT_FPS = 50.0
"""The control rate: training advances the clip one frame per policy step."""


def k1_joint_name(name: str) -> str:
  """The model's name for a dataset joint: ``Left_Hip_Yaw`` -> ``left_hip_yaw_joint``."""
  prefix = "aa" if name.startswith("Head_") or name.endswith("Shoulder_Pitch") else ""
  return f"{prefix}{name.lower()}_joint"


def joint_order(clip_joints: list[str], model_joints: list[str]) -> list[int]:
  """Dataset column of each model joint. Raises unless the joints match one to one."""
  names = [k1_joint_name(name) for name in clip_joints]
  if sorted(names) != sorted(model_joints):
    raise ValueError(
      f"clip and K1 joints differ: {sorted(set(names) ^ set(model_joints))}"
    )
  return [names.index(name) for name in model_joints]


class ClipLoader(MotionLoader):
  """mjlab's resampling and velocities, fed from arrays instead of a CSV file."""

  def __init__(self, clip: dict, joint_names: list[str]):
    self._clip = clip
    super().__init__(clip["name"], joint_names, clip["fps"], OUTPUT_FPS, "cpu")

  def _load_motion(self) -> None:
    def tensor(key: str) -> torch.Tensor:
      return torch.tensor(self._clip[key], dtype=torch.float32)

    order = joint_order(self._clip["joint_names"], self.joint_names)
    self.motion_base_poss_input = tensor("root_pos")
    self.motion_base_rots_input = tensor("root_rot_xyzw")[:, [3, 0, 1, 2]]
    self.motion_dof_poss_input = tensor("dof_pos")[:, order]
    self.input_frames = len(self.motion_dof_poss_input)
    self.duration = (self.input_frames - 1) * self.input_dt


def lowest_foot_heights(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
  """Height of the lowest foot-box corner above the floor in each frame."""
  data = mujoco.MjData(model)
  feet = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
  heights = np.empty(len(qpos))
  for i, q in enumerate(qpos):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    # A box reaches |R_z| . size below its centre.
    heights[i] = min(
      data.geom_xpos[g, 2] - np.abs(data.geom_xmat[g, 6:]) @ model.geom_size[g]
      for g in feet
    )
  return heights


def main(
  input_file: Path = Path("data/k1/raw/motions.parquet"),
  output_dir: Path = Path("data/k1/npz"),
) -> None:
  robot = Entity(get_k1_robot_cfg())
  model = robot.spec.compile()
  joint_names = list(robot.joint_names)
  limits = np.array([model.joint(name).range for name in joint_names])
  output_dir.mkdir(parents=True, exist_ok=True)

  for clip in pq.read_table(input_file).to_pylist():
    motion = ClipLoader(clip, joint_names)
    root_pos = motion.motion_base_poss.numpy()
    root_quat = motion.motion_base_rots.numpy()
    joint_pos = motion.motion_dof_poss.numpy()
    np.savez(
      output_dir / f"{clip['name']}.npz",
      fps=[OUTPUT_FPS],
      joint_names=joint_names,
      joint_pos=joint_pos,
      joint_vel=motion.motion_dof_vels.numpy(),
      root_pos_w=root_pos,
      root_quat_w=root_quat,
      root_lin_vel_w=motion.motion_base_lin_vels.numpy(),
      root_ang_vel_w=motion.motion_base_ang_vels.numpy(),
    )

    feet = lowest_foot_heights(model, np.hstack([root_pos, root_quat, joint_pos]))
    low, mid, high = np.percentile(feet, [0, 50, 100]) * 100
    print(f"  lowest foot height: min {low:.1f}, median {mid:.1f}, max {high:.1f} cm")
    excess = np.maximum(limits[:, 0] - joint_pos, joint_pos - limits[:, 1])
    for j in np.flatnonzero(excess.max(axis=0) > 1e-3):
      print(
        f"  {joint_names[j]} past its limit by up to {excess[:, j].max():.3f} rad"
        f" in {(excess[:, j] > 1e-3).mean():.1%} of frames"
      )


if __name__ == "__main__":
  tyro.cli(main)
