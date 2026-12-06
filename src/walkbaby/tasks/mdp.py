"""MDP functions for the pick-and-place task.

Every function here is plain NumPy over a batch of environments, so it can be
tested without a simulation.

Sign convention: a function whose name ends in ``_penalty`` or ``_cost`` returns
a value <= 0 and takes a POSITIVE weight; every other function returns >= 0 and
takes a positive weight too. The weighted value of a penalty is therefore <= 0
by construction, and on every run each logged penalty term must be <= 0.
"""

from __future__ import annotations

import numpy as np


##
# Observations.
##


def joint_pos_rel(qpos: np.ndarray, addresses: np.ndarray, home: np.ndarray) -> np.ndarray:
    """Joint positions relative to the HOME pose, ``(n, njoint)``."""
    return qpos[:, addresses] - home


def joint_vel(qvel: np.ndarray, addresses: np.ndarray) -> np.ndarray:
    """Joint velocities, ``(n, njoint)``."""
    return qvel[:, addresses]


##
# Rewards. All of these return >= 0.
##


def reach_reward(
    site_pos: np.ndarray, cube_pos: np.ndarray, std: float
) -> np.ndarray:
    """Gaussian kernel on the distance from the grasp site to the cube."""
    error = np.sum(np.square(cube_pos - site_pos), axis=-1)
    return np.exp(-error / std**2)


def grasp_reward(found: np.ndarray) -> np.ndarray:
    """1.0 while the gripper touches the target cube.

    ``found`` is ``(n, nsensors)``; any sensor seeing a contact counts.
    """
    return found.any(axis=-1).astype(np.float64)


def lift_reward(
    cube_height: np.ndarray, grasp: np.ndarray, std: float
) -> np.ndarray:
    """Gaussian on the cube's height above the table, gated on the grasp.

    Without the gate the policy is paid for pushing the cube along the table,
    which is not a lift.
    """
    return np.exp(-np.square(cube_height) / std**2) * grasp


def place_reward(
    cube_pos: np.ndarray, goal_pos: np.ndarray, grasp: np.ndarray, std: float
) -> np.ndarray:
    """Gaussian on the cube's distance to the goal point, gated on the grasp."""
    error = np.sum(np.square(cube_pos - goal_pos), axis=-1)
    return np.exp(-error / std**2) * grasp


def in_box(
    cube_pos: np.ndarray,
    box_center: tuple[float, float],
    inner_half: float,
    box_top: float,
    table_height: float,
) -> np.ndarray:
    """Boolean per environment: the cube rests inside the box.

    The cube's centre must be within the box's inner footprint and below the
    rim's top edge.
    """
    inside_xy = (np.abs(cube_pos[:, 0] - box_center[0]) < inner_half) & (
        np.abs(cube_pos[:, 1] - box_center[1]) < inner_half
    )
    return inside_xy & (cube_pos[:, 2] < table_height + box_top)


def success_reward(inside: np.ndarray) -> np.ndarray:
    """1.0 while the cube counts as inside the box."""
    return inside.astype(np.float64)


##
# Terminations.
##


def cube_dropped(
    cube_pos: np.ndarray, table_height: float, floor_height: float
) -> np.ndarray:
    """True when the cube has left the table and is falling to the floor."""
    return cube_pos[:, 2] < table_height + floor_height


def illegal_contact(force: np.ndarray, threshold: float) -> np.ndarray:
    """True when the gripper presses on the workspace harder than ``threshold``.

    ``force`` is ``(n, nsensors, 3)``; the strongest contact wins.
    """
    magnitude = np.linalg.norm(force, axis=-1).max(axis=-1)
    return magnitude > threshold


def nan_detected(qpos: np.ndarray) -> np.ndarray:
    """True when a simulation has gone non-finite."""
    return ~np.isfinite(qpos).all(axis=-1)


##
# Penalties. All of these return <= 0.
##


def action_rate_cost(action: np.ndarray, previous_action: np.ndarray) -> np.ndarray:
    """Squared change of the action between two policy steps."""
    return -np.sum(np.square(action - previous_action), axis=-1)


def joint_pos_limit_cost(
    qpos: np.ndarray,
    addresses: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    margin: float = 0.0,
) -> np.ndarray:
    """How far the joints are past their range, summed over joints."""
    position = qpos[:, addresses]
    below = np.maximum(lower - margin - position, 0.0)
    above = np.maximum(position - upper + margin, 0.0)
    return -np.sum(below + above, axis=-1)


def joint_velocity_hinge_cost(
    qvel: np.ndarray, addresses: np.ndarray, max_vel: float
) -> np.ndarray:
    """How far the joints exceed ``max_vel``, summed over joints."""
    excess = np.maximum(np.abs(qvel[:, addresses]) - max_vel, 0.0)
    return -np.sum(excess, axis=-1)
