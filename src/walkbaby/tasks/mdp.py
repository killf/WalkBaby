"""Custom MDP functions for the pick-and-place task.

Everything the task needs beyond mjlab's stock terms lives here, grouped by
role. Sign convention: functions whose name ends in ``_penalty`` return a value
<= 0 and take a POSITIVE weight; every other function returns >= 0 and takes a
NEGATIVE weight when it is a cost. On every run, each ``Episode_Reward/<term>``
in wandb must be <= 0 for the penalties.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

##
# Observations.
##


def object_pos_in_base(
    env: ManagerBasedRlEnv,
    object_name: str,
    base_pos: tuple[float, float, float],
) -> torch.Tensor:
    """Object position relative to the arm's base, in the env frame.

    ``base_pos`` is the arm base in the env frame. The base is axis-aligned with
    the env frame, so no rotation is applied. Privileged: critic only.
    """
    obj: Entity = env.scene[object_name]
    base_w = env.scene.env_origins + torch.tensor(
        base_pos, device=env.device, dtype=torch.float32
    )
    return obj.data.root_link_pos_w - base_w


##
# Rewards. All of these return >= 0 and take positive weights.
##


def reach_object_reward(
    env: ManagerBasedRlEnv,
    object_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian kernel on the distance from the grasp site to the object."""
    robot: Entity = env.scene[asset_cfg.name]
    obj: Entity = env.scene[object_name]
    ee_pos_w = robot.data.site_pos_w[:, asset_cfg.site_ids].squeeze(1)
    error = torch.sum(torch.square(obj.data.root_link_pos_w - ee_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def grasp_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """1.0 while the gripper is in contact with the target cube.

    The sensor data may carry a history dimension, so everything after the
    environment axis is flattened before the reduction.
    """
    sensor = env.scene[sensor_name]
    found = sensor.data.found
    return found.reshape(found.shape[0], -1).any(dim=-1).float()


def lift_reward(
    env: ManagerBasedRlEnv,
    object_name: str,
    sensor_name: str,
    table_height: float,
    std: float,
) -> torch.Tensor:
    """Gaussian on the cube's height above the table, gated on the grasp.

    Without the gate the policy is paid for pushing the cube along the table,
    which is not a lift.
    """
    obj: Entity = env.scene[object_name]
    height = obj.data.root_link_pos_w[:, 2] - table_height
    return torch.exp(-torch.square(height) / std**2) * grasp_reward(env, sensor_name)


def place_reward(
    env: ManagerBasedRlEnv,
    object_name: str,
    sensor_name: str,
    goal_pos: tuple[float, float, float],
    std: float,
) -> torch.Tensor:
    """Gaussian on the cube's distance to the goal point, gated on the grasp.

    ``goal_pos`` is in the env frame, so every environment gets its own goal.
    """
    obj: Entity = env.scene[object_name]
    goal_w = env.scene.env_origins + torch.tensor(
        goal_pos, device=env.device, dtype=torch.float32
    )
    error = torch.sum(torch.square(obj.data.root_link_pos_w - goal_w), dim=-1)
    return torch.exp(-error / std**2) * grasp_reward(env, sensor_name)


def in_box(
    env: ManagerBasedRlEnv,
    object_name: str,
    box_center: tuple[float, float],
    inner_half: float,
    box_top: float,
    table_height: float,
) -> torch.Tensor:
    """Boolean per environment: the cube rests inside the box.

    The cube's centre must be within the box's inner footprint and below the
    rim's top edge. ``box_center`` is in the env frame's xy plane. Used as the
    success termination and as the success reward.
    """
    obj: Entity = env.scene[object_name]
    rel = obj.data.root_link_pos_w - env.scene.env_origins
    inside_xy = (torch.abs(rel[:, 0] - box_center[0]) < inner_half) & (
        torch.abs(rel[:, 1] - box_center[1]) < inner_half
    )
    below_rim = rel[:, 2] < (table_height + box_top)
    return inside_xy & below_rim


def success_reward(
    env: ManagerBasedRlEnv,
    object_name: str,
    box_center: tuple[float, float],
    inner_half: float,
    box_top: float,
    table_height: float,
) -> torch.Tensor:
    """1.0 on the step the cube first counts as inside the box."""
    return in_box(
        env, object_name, box_center, inner_half, box_top, table_height
    ).float()


def cube_height_above_table(
    env: ManagerBasedRlEnv, object_name: str, table_height: float
) -> torch.Tensor:
    """Metric: cube height above the table surface, in metres."""
    obj: Entity = env.scene[object_name]
    return obj.data.root_link_pos_w[:, 2] - table_height


##
# Terminations.
##


def cube_dropped(
    env: ManagerBasedRlEnv,
    object_name: str,
    table_height: float,
    floor_height: float,
) -> torch.Tensor:
    """True when the cube has left the table and is falling to the floor."""
    obj: Entity = env.scene[object_name]
    return obj.data.root_link_pos_w[:, 2] < (table_height + floor_height)
