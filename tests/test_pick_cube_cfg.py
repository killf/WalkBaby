"""Configuration invariants for the pick-and-place task.

CPU only: these build the config dataclasses and inspect them, without
compiling a scene or stepping physics. The model-level facts live in
test_so101_model.py.
"""

import subprocess
import sys

import pytest

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws
from walkbaby.tasks import pick_cube_env_cfg as task

TASK_ID = "WalkBaby-PickCube-ArmOnly"


@pytest.fixture(scope="module")
def cfg():
    return task.make_pick_cube_env_cfg()


def test_control_rate_is_30hz(cfg):
    """Training and the real driver's 30 Hz ceiling must agree, or the policy
    has to be retrained for deployment."""
    step = task.PHYSICS_TIMESTEP * cfg.decimation
    assert step == pytest.approx(1.0 / 30.0, abs=1e-9)


def test_penalty_weights_are_negative(cfg):
    """Every cost term must have a negative weight.

    mjlab 1.6.1's joint_velocity_hinge_penalty returns >= 0 despite its
    docstring, so a positive weight would turn it into a reward.
    """
    for name in ("action_rate_l2", "joint_pos_limits", "joint_vel_hinge"):
        weight = cfg.rewards[name].weight
        assert weight < 0, f"{name} has weight {weight}, which pays for the violation"


def test_task_rewards_are_positive(cfg):
    for name in ("reach", "grasp", "lift", "place", "success"):
        assert cfg.rewards[name].weight > 0, f"{name} must be a positive reward"


def test_lift_and_place_are_gated_on_the_grasp(cfg):
    """Without the gate the policy is paid for pushing the cube along the table."""
    assert cfg.rewards["lift"].params["sensor_name"] == "jaw_cube_contact"
    assert cfg.rewards["place"].params["sensor_name"] == "jaw_cube_contact"


def test_observation_groups(cfg):
    assert set(cfg.observations) == {"actor", "critic", "camera"}
    assert set(cfg.observations["camera"].terms) == {"front_rgb", "wrist_rgb"}


def test_termination_terms(cfg):
    """The episode must end on timeout, success, a dropped cube, an illegal
    contact and a non-finite state — a NaN that runs on poisons the whole batch."""
    assert set(cfg.terminations) == {
        "time_out",
        "success",
        "cube_dropped",
        "ee_workspace_collision",
        "nan",
    }
    assert cfg.terminations["time_out"].time_out is True


def test_actor_never_sees_the_cube_pose(cfg):
    """The target is identified by colour, so the actor must find it visually."""
    assert "cube_pos" not in cfg.observations["actor"].terms
    assert "cube_pos" in cfg.observations["critic"].terms


def test_action_terms_cover_every_joint_once(cfg):
    covered = []
    for term in cfg.actions.values():
        covered.extend(term.actuator_names)
    assert sorted(covered) == sorted(so101.ALL_JOINTS)


def test_every_entity_is_positioned_on_reset(cfg):
    """Fixed-base entities stack at the origin without a reset event."""
    for name in ("reset_robot", "reset_workspace", "reset_cube"):
        assert name in cfg.events
    for cube in ws.DISTRACTOR_CUBES:
        assert f"reset_{cube}" in cfg.events


def test_every_floating_entity_has_a_reset(cfg):
    floating = {ws.TARGET_CUBE, *ws.DISTRACTOR_CUBES}
    reset_targets = {
        term.params["asset_cfg"].name
        for term in cfg.events.values()
        if term.func.__name__ == "reset_root_state_uniform"
    }
    assert floating <= reset_targets


def test_runner_obs_groups_match_the_config(cfg):
    rl = task.pick_cube_ppo_runner_cfg()
    assert rl.obs_groups["actor"] == ("actor", "camera")
    assert rl.obs_groups["critic"] == ("critic", "camera")
    assert set(rl.obs_groups["actor"]) <= set(cfg.observations)


def test_vision_actor_is_configured():
    rl = task.pick_cube_ppo_runner_cfg()
    assert rl.actor.cnn_cfg is not None
    assert rl.actor.class_name == task.VISION_MODEL_CLS
    assert rl.critic.cnn_cfg is not None


def test_observation_normalization_is_on():
    """The normalizer has to be baked into the ONNX written next to each checkpoint."""
    rl = task.pick_cube_ppo_runner_cfg()
    assert rl.actor.obs_normalization
    assert rl.critic.obs_normalization


def test_play_cfg_drops_corruption_and_curriculum():
    play = task.make_pick_cube_env_cfg(play=True)
    assert play.observations["actor"].enable_corruption is False
    assert play.curriculum == {}
    assert play.episode_length_s > 1e6


def test_task_is_registered():
    from mjlab.tasks.registry import list_tasks

    assert TASK_ID in list_tasks()


def test_robot_modules_import_first_still_registers_the_task():
    """`import mjlab` loads every registered task package, and walkbaby.tasks
    imports walkbaby.robot. A module-level mjlab import in the robot modules
    therefore made `import walkbaby.robot...` circular, which mjlab swallows as
    a warning and the task ends up unregistered. Runs in a subprocess so the
    import order is the one under test."""
    code = (
        "import walkbaby.robot.so101_constants;"
        "from mjlab.tasks.registry import list_tasks;"
        f"assert {TASK_ID!r} in list_tasks(), list_tasks()"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
