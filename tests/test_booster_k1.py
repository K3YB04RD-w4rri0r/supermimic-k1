"""The K1 asset exposes what the tracking task looks up by name."""

import mujoco
import numpy as np
import pytest
from mjlab.entity import Entity

from supermimic.assets.booster_k1 import K1_XML, get_k1_robot_cfg

pytestmark = pytest.mark.skipif(
  not K1_XML.exists(), reason="K1 model not downloaded (scripts/setup.sh)"
)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
  return Entity(get_k1_robot_cfg()).spec.compile()


def test_imu_sensors_read_trunk_velocity_in_the_trunk_frame(model):
  data = mujoco.MjData(model)
  data.qpos[:7] = (0.0, 0.0, 1.0, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))  # yaw 90 deg
  data.qvel[:6] = (1.0, 0.0, 0.0, 0.1, 0.2, 0.3)  # world linear, body angular
  mujoco.mj_forward(model, data)
  np.testing.assert_allclose(
    data.sensor("imu_lin_vel").data, (0.0, -1.0, 0.0), atol=1e-6
  )
  np.testing.assert_allclose(
    data.sensor("imu_ang_vel").data, (0.1, 0.2, 0.3), atol=1e-6
  )


@pytest.mark.parametrize("side", ["left", "right"])
def test_foot_geom_is_the_colliding_box_of_its_foot(model, side):
  geom = model.geom(f"{side}_foot_collision")
  assert model.body(geom.bodyid[0]).name == f"{side}_ankle_roll_link"
  assert geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
  assert geom.contype[0] and geom.conaffinity[0]
