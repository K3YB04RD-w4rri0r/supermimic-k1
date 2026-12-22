"""Dataset joints are matched to the K1 model's by name."""

import pytest

from supermimic.scripts.convert_k1_motions import joint_order


def test_joint_order_follows_the_model():
  clip = ["Left_Knee_Pitch", "Head_Yaw", "Right_Shoulder_Pitch"]
  model = ["aahead_yaw_joint", "aaright_shoulder_pitch_joint", "left_knee_pitch_joint"]
  assert joint_order(clip, model) == [1, 2, 0]


def test_joint_order_rejects_an_unknown_joint():
  with pytest.raises(ValueError, match="waist_yaw_joint"):
    joint_order(["Waist_Yaw"], ["left_knee_pitch_joint"])
