"""Pick the target cube off the table and put it into the box beside it.

Built as a standalone ``ManagerBasedRlEnvCfg`` so every knob is visible in one
place. The observation noise and fingertip-friction randomization follow
mjlab's ``lift_cube`` template; the camera group and the CNN actor follow its
``yam_lift_cube_vision`` variant.
"""

from mjlab.envs import ManagerBasedRlEnvCfg, mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    ActionTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import CameraSensorCfg, ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation import mdp as manipulation_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws
from walkbaby.tasks import mdp

##
# Tuned constants.
##

IMAGE_SIZE = 128
"""Camera resolution. A 30 mm cube seen from the front camera at ~0.39 m spans
about 6 % of the image height, so 64 px would leave it at ~4 px and make the
colour unreadable. Revisit with D8."""

PHYSICS_TIMESTEP = 1.0 / 240.0
DECIMATION = 8
"""(1/240) s x 8 = 1/30 s per policy step, i.e. exactly 30 Hz. This matches
LeRobot's environments and the real driver's 30 Hz ceiling, so no resampling is
needed. The model's own option is 0.005 s (200 Hz); 240 Hz keeps the step finer
than the one the grasp was validated at."""

EPISODE_LENGTH_S = 10.0
NUM_ENVS = 4096
ENV_SPACING = 1.0
"""One metre between environment origins; the table is 0.8 m wide."""

SCENE_EXTENT = 1.0
"""Override for ``mjModel.stat.extent``. With 4096 environments on a 64 m grid
the automatic extent is far too large for the wrist camera, which sits a few
centimetres from the gripper."""

NCONMAX = 256
NJMAX = 2048

REACH_STD = 0.10
LIFT_STD = 0.05
PLACE_STD = 0.08
JOINT_VEL_LIMIT = 2.0
"""Hinge limit for the joint-velocity penalty, rad/s. The STS3215's own ceiling
is about 5.1 rad/s; the template's 0.5 rad/s would tax the reaching motion this
task needs."""

CUBE_POSE_RANGE = {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "yaw": (-0.35, 0.35)}
DISTRACTOR_POSE_RANGE = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "yaw": (-3.14, 3.14)}

ARM_BASE_POS = (0.0, 0.0, ws.TABLE_HEIGHT)
GOAL_POS = (
    ws.BOX_CENTER[0],
    ws.BOX_CENTER[1],
    ws.TABLE_HEIGHT + ws.BOX_FLOOR + ws.CUBE_SIZE / 2.0,
)
"""Where the cube rests once it is inside the box, in the env frame."""

##
# Observation, action, event, reward and termination terms.
##


def _actor_terms() -> dict[str, ObservationTermCfg]:
    return {
        "joint_pos": ObservationTermCfg(
            func=base_mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=so101.ALL_JOINTS)},
        ),
        "joint_vel": ObservationTermCfg(
            func=base_mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=so101.ALL_JOINTS)},
        ),
        "actions": ObservationTermCfg(func=base_mdp.last_action),
    }


def _critic_terms() -> dict[str, ObservationTermCfg]:
    terms = _actor_terms()
    for term in terms.values():
        term.noise = None
    terms["cube_pos"] = ObservationTermCfg(
        func=mdp.object_pos_in_base,
        params={"object_name": ws.TARGET_CUBE, "base_pos": ARM_BASE_POS},
    )
    return terms


def _camera_terms() -> dict[str, ObservationTermCfg]:
    return {
        "front_rgb": ObservationTermCfg(
            func=manipulation_mdp.camera_rgb, params={"sensor_name": "front"}
        ),
        "wrist_rgb": ObservationTermCfg(
            func=manipulation_mdp.camera_rgb, params={"sensor_name": "wrist"}
        ),
    }


def _actions() -> dict[str, ActionTermCfg]:
    # One term named `joint_pos`, exactly like mjlab's lift_cube template:
    # mjlab's ONNX metadata builder looks the action term up by that name, so
    # splitting arm and gripper into separate terms breaks the export.
    return {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=so101.ALL_JOINTS,
            scale=0.5,
            use_default_offset=True,
        ),
    }


def _events() -> dict[str, EventTermCfg]:
    events: dict[str, EventTermCfg] = {
        # Fixed-base entities are only positioned per environment by this event.
        "reset_robot": EventTermCfg(
            func=base_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_workspace": EventTermCfg(
            func=base_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("workspace"),
            },
        ),
        "reset_joints": EventTermCfg(
            func=base_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "reset_cube": EventTermCfg(
            func=base_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": CUBE_POSE_RANGE,
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(ws.TARGET_CUBE),
            },
        ),
    }
    for name in ws.DISTRACTOR_CUBES:
        events[f"reset_{name}"] = EventTermCfg(
            func=base_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": DISTRACTOR_POSE_RANGE,
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(name),
            },
        )
    fingertip = SceneEntityCfg("robot", geom_names=(so101.FINGERTIP_GEOMS,))
    events["fingertip_friction_slide"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": fingertip,
            "operation": "abs",
            "distribution": "uniform",
            "axes": [0],
            "ranges": (0.3, 1.5),
        },
    )
    events["fingertip_friction_spin"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": fingertip,
            "operation": "abs",
            "distribution": "log_uniform",
            "axes": [1],
            "ranges": (1e-4, 2e-2),
        },
    )
    events["fingertip_friction_roll"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": fingertip,
            "operation": "abs",
            "distribution": "log_uniform",
            "axes": [2],
            "ranges": (1e-5, 5e-3),
        },
    )
    return events


def _rewards() -> dict[str, RewardTermCfg]:
    return {
        "reach": RewardTermCfg(
            func=mdp.reach_object_reward,
            weight=1.0,
            params={
                "object_name": ws.TARGET_CUBE,
                "std": REACH_STD,
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=(so101.GRASP_SITE,)
                ),
            },
        ),
        "grasp": RewardTermCfg(
            func=mdp.grasp_reward,
            weight=0.5,
            params={"sensor_name": "jaw_cube_contact"},
        ),
        "lift": RewardTermCfg(
            func=mdp.lift_reward,
            weight=1.0,
            params={
                "object_name": ws.TARGET_CUBE,
                "sensor_name": "jaw_cube_contact",
                "table_height": ws.TABLE_HEIGHT,
                "std": LIFT_STD,
            },
        ),
        "place": RewardTermCfg(
            func=mdp.place_reward,
            weight=1.0,
            params={
                "object_name": ws.TARGET_CUBE,
                "sensor_name": "jaw_cube_contact",
                "goal_pos": GOAL_POS,
                "std": PLACE_STD,
            },
        ),
        "success": RewardTermCfg(
            func=mdp.success_reward,
            weight=10.0,
            params={
                "object_name": ws.TARGET_CUBE,
                "box_center": ws.BOX_CENTER,
                "inner_half": ws.BOX_INNER / 2.0,
                "box_top": ws.BOX_TOP,
                "table_height": ws.TABLE_HEIGHT,
            },
        ),
        "action_rate_l2": RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.01),
        "joint_pos_limits": RewardTermCfg(
            func=base_mdp.joint_pos_limits,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        # The function returns >= 0 (its docstring claims otherwise), so the
        # weight must be negative. See docs/task-design/pick-cube.md 2.5.
        "joint_vel_hinge": RewardTermCfg(
            func=manipulation_mdp.joint_velocity_hinge_penalty,
            weight=-0.01,
            params={
                "max_vel": JOINT_VEL_LIMIT,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }


def _terminations() -> dict[str, TerminationTermCfg]:
    return {
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "success": TerminationTermCfg(
            func=mdp.in_box,
            params={
                "object_name": ws.TARGET_CUBE,
                "box_center": ws.BOX_CENTER,
                "inner_half": ws.BOX_INNER / 2.0,
                "box_top": ws.BOX_TOP,
                "table_height": ws.TABLE_HEIGHT,
            },
        ),
        "cube_dropped": TerminationTermCfg(
            func=mdp.cube_dropped,
            params={
                "object_name": ws.TARGET_CUBE,
                "table_height": ws.TABLE_HEIGHT,
                "floor_height": -0.05,
            },
        ),
        "ee_workspace_collision": TerminationTermCfg(
            func=manipulation_mdp.illegal_contact,
            params={
                "sensor_name": "ee_workspace_contact",
                "force_threshold": 10.0,
            },
        ),
        "nan": TerminationTermCfg(func=base_mdp.nan_detection),
    }


def _sensors() -> tuple[object, ...]:
    return (
        ContactSensorCfg(
            name="jaw_cube_contact",
            primary=ContactMatch(
                mode="subtree", pattern=so101.GRIPPER_BODY, entity="robot"
            ),
            secondary=ContactMatch(
                mode="body", pattern="cube", entity=ws.TARGET_CUBE
            ),
            fields=("found",),
            reduce="none",
            num_slots=8,
            history_length=1,
        ),
        ContactSensorCfg(
            name="ee_workspace_contact",
            primary=ContactMatch(
                mode="subtree", pattern=so101.GRIPPER_BODY, entity="robot"
            ),
            secondary=ContactMatch(
                mode="body", pattern="workspace", entity="workspace"
            ),
            fields=("found", "force"),
            reduce="none",
            num_slots=4,
            history_length=4,
        ),
        # Groups 0-2 are the table, cubes, box and the arm's visual meshes; the
        # collision geoms (groups 3 and 4) stay hidden, as a real camera would
        # not see them.
        CameraSensorCfg(
            name="front",
            camera_name="workspace/front",
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            data_types=("rgb",),
            enabled_geom_groups=(0, 1, 2),
            use_shadows=False,
            use_textures=True,
        ),
        CameraSensorCfg(
            name="wrist",
            camera_name="robot/wrist_cam",
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            data_types=("rgb",),
            enabled_geom_groups=(0, 1, 2),
            use_shadows=False,
            use_textures=True,
        ),
    )


def make_pick_cube_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Environment configuration for the arm-only embodiment."""
    entities = {
        "robot": so101.get_so101_robot_cfg(),
        "workspace": ws.get_workspace_cfg(),
        ws.TARGET_CUBE: ws.get_cube_cfg(ws.TARGET_CUBE, ws.CUBE_SPAWN),
    }
    for name in ws.DISTRACTOR_CUBES:
        entities[name] = ws.get_cube_cfg(name, ws.DISTRACTOR_SPAWNS[name])

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=NUM_ENVS,
            env_spacing=ENV_SPACING,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities=entities,
            sensors=_sensors(),
            extent=SCENE_EXTENT,
        ),
        observations={
            "actor": ObservationGroupCfg(_actor_terms(), enable_corruption=True),
            "critic": ObservationGroupCfg(_critic_terms(), enable_corruption=False),
            "camera": ObservationGroupCfg(
                _camera_terms(), enable_corruption=False, concatenate_terms=True
            ),
        },
        actions=_actions(),
        commands={},
        events=_events(),
        rewards=_rewards(),
        terminations=_terminations(),
        curriculum={
            "joint_vel_hinge_weight": CurriculumTermCfg(
                func=manipulation_mdp.reward_curriculum,
                params={
                    "reward_name": "joint_vel_hinge",
                    "stages": [
                        {"step": 0, "weight": -0.01},
                        {"step": 500 * 24, "weight": -0.1},
                        {"step": 1000 * 24, "weight": -1.0},
                    ],
                },
            ),
        },
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base",
            distance=1.0,
            elevation=-20.0,
            azimuth=120.0,
        ),
        sim=SimulationCfg(
            nconmax=NCONMAX,
            njmax=NJMAX,
            mujoco=MujocoCfg(
                timestep=PHYSICS_TIMESTEP,
                iterations=10,
                ls_iterations=20,
                impratio=10,
                cone="elliptic",
            ),
        ),
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
    )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.curriculum = {}

    return cfg


##
# PPO runner configuration.
##

VISION_CNN_CFG = {
    "output_channels": [16, 32],
    "kernel_size": [5, 3],
    "stride": [2, 2],
    "padding": "zeros",
    "activation": "elu",
    "max_pool": False,
    "global_pool": "none",
    "spatial_softmax": True,
    "spatial_softmax_temperature": 1.0,
}
VISION_MODEL_CLS = "mjlab.rl.spatial_softmax:SpatialSoftmaxCNNModel"


def pick_cube_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=VISION_CNN_CFG,
            class_name=VISION_MODEL_CLS,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256, 128),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=VISION_CNN_CFG,
            class_name=VISION_MODEL_CLS,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="walkbaby_pick_cube",
        wandb_project="walkbaby",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=3_000,
        obs_groups={
            "actor": ("actor", "camera"),
            "critic": ("critic", "camera"),
        },
    )
