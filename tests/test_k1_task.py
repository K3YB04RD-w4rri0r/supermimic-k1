"""The K1 task builds and steps in the simulator on a clip of the K1 standing."""

import numpy as np
import pytest
import torch
from mjlab.entity import Entity
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.assets.booster_k1 import K1_XML, get_k1_robot_cfg
from supermimic.scripts.train_utils import create_env
from supermimic.sim_context import SimContext

pytestmark = pytest.mark.skipif(
  not K1_XML.exists(), reason="K1 model not downloaded (scripts/setup.sh)"
)

NUM_ENVS = 2
NUM_JOINTS = 22


@pytest.fixture(scope="module")
def env(tmp_path_factory):
  robot = Entity(get_k1_robot_cfg())
  frames = 100
  root_pos = np.tile([0.0, 0.0, 0.543], (frames, 1))
  root_quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1))
  path = tmp_path_factory.mktemp("motion") / "stand.npz"
  np.savez(
    path,
    fps=[50.0],
    joint_names=list(robot.joint_names),
    joint_pos=np.zeros((frames, NUM_JOINTS)),
    joint_vel=np.zeros((frames, NUM_JOINTS)),
    root_pos_w=root_pos,
    root_quat_w=root_quat,
    root_lin_vel_w=np.zeros((frames, 3)),
    root_ang_vel_w=np.zeros((frames, 3)),
  )
  cfg = load_env_cfg("SuperMimic-GenCoord-K1")
  cfg.commands["motion"].motion_file = str(path)
  env = create_env(cfg, NUM_ENVS, "cpu")
  yield env
  env.close()


def test_observation_sizes(env):
  obs, _ = env.reset()
  assert env.num_actions == NUM_JOINTS
  # gravity, angular velocity, then joint positions, velocities and last action.
  assert obs["actor"].shape == (NUM_ENVS, 3 + 3 + 3 * NUM_JOINTS)
  assert obs["full_state"].shape == (NUM_ENVS, 13 + 2 * NUM_JOINTS)
  # Ten frames of joint positions and velocities, anchor position and rot6d.
  assert obs["goal"].shape == (NUM_ENVS, 10 * (2 * NUM_JOINTS + 3 + 6))


def test_steps_stay_finite(env):
  env.reset()
  for _ in range(5):
    obs, reward, _, _ = env.step(torch.zeros(NUM_ENVS, NUM_JOINTS))
    assert reward.isfinite().all()
    assert all(group.isfinite().all() for group in obs.values())


def test_sim_context_finds_the_k1_randomizations(env):
  context = SimContext.from_env(env.unwrapped)
  # Foot friction, trunk centre of mass, one encoder bias per joint.
  assert context.output_dim == 1 + 3 + NUM_JOINTS
  friction = context.read(env.unwrapped)[:, context.find("foot_friction")]
  assert friction.abs().max() <= 1.0 + 1e-3
