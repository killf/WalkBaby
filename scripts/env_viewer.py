import argparse
import time
from dataclasses import replace

import mujoco
import mujoco.viewer
import numpy as np

from walkbaby.scene import assemble
from walkbaby.scene import ground
from walkbaby.scene.trash import designs
from walkbaby.tasks import make_env
from walkbaby.tasks import task_ids
from walkbaby.tasks.pick_cube import DOMAIN_RANDOMIZATION
from walkbaby.tasks.pick_cube import PickCubeConfig

VISIBLE_GROUPS = (1, 1, 1, 0, 1, 1)
"""Groups 0-2 and 4-5 are visual; group 3 is collision-only and never drawn."""

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show one WalkBaby environment.")
    parser.add_argument("--task", choices=task_ids(), default=task_ids()[0])
    parser.add_argument("--seed", type=int, default=-1, help="-1 draws a fresh seed")
    parser.add_argument("--random", action="store_true", help="random actions, not a held HOME")
    parser.add_argument(
        "--steps", type=int, default=0, help="steps before exiting; 0 runs until closed"
    )
    parser.add_argument("--no-ui", action="store_true", help="hide the viewer's side panels")
    parser.add_argument("--ground-style", choices=ground.STYLES, help="the ground's style")
    parser.add_argument("--trash-design", choices=designs.DESIGNS, help="the trash can's design")
    parser.add_argument(
        "--dr",
        action="store_true",
        help="widen the scene randomization (drawn once at startup)",
    )
    args = parser.parse_args(argv)
    if args.dr and (args.ground_style or args.trash_design):
        parser.error("--dr cannot be combined with --ground-style or --trash-design")
    return args


def build_config(args: argparse.Namespace) -> PickCubeConfig:
    """The scene the viewer shows: the task's defaults plus what was asked for."""
    scene = assemble.SceneConfig()
    if args.ground_style is not None:
        scene = replace(scene, ground_style=args.ground_style)
    if args.trash_design is not None:
        scene = replace(scene, trash=replace(scene.trash, design=args.trash_design))
    randomization = DOMAIN_RANDOMIZATION if args.dr else assemble.RandomizationConfig()
    return PickCubeConfig(scene=scene, randomization=randomization)


def describe(env, observation: dict[str, np.ndarray]) -> None:
    """Print what the environment is actually showing."""
    policy_step = env.decimation * assemble.PHYSICS_TIMESTEP
    shapes = "  ".join(f"{name} {tuple(value.shape)}" for name, value in observation.items())
    print(f"observation    {shapes}")
    print(f"action         {env.action_dim} joints")
    print(
        f"control rate   {1.0 / policy_step:.1f} Hz "
        f"({env.decimation} x {assemble.PHYSICS_TIMESTEP:.6f} s)"
    )
    print(f"episode        {env.max_episode_steps} steps")
    print(f"ground         {ground.active_style(env.model)}")
    print(f"trash can      {env.config.scene.trash.design}")
    cube = env.config.scene.cube
    color = env.model.geom_rgba[
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"{cube.name}/{assemble.CUBE_GEOM}")
    ]
    print(f"cube           {','.join(f'{value:.2f}' for value in color[:3])}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = args.seed if args.seed >= 0 else int(np.random.default_rng().integers(0, 2**31 - 1))
    print(f"seed           {seed}")
    env = make_env(args.task, seed=seed, config=build_config(args))
    rng = np.random.default_rng(seed)
    policy_step = env.decimation * assemble.PHYSICS_TIMESTEP
    try:
        observation = env.reset()
        describe(env, observation)

        with mujoco.viewer.launch_passive(
            env.model,
            env.data,
            show_left_ui=not args.no_ui,
            show_right_ui=not args.no_ui,
        ) as viewer:
            # The arm stands on the floor; the cube and the trash can are beside it.
            viewer.cam.lookat[:] = (0.12, -0.02, 0.05)
            viewer.cam.distance = 0.8
            viewer.cam.elevation = -25
            viewer.cam.azimuth = 120
            viewer.opt.geomgroup[:] = VISIBLE_GROUPS

            step = 0
            while viewer.is_running() and (args.steps == 0 or step < args.steps):
                started = time.perf_counter()
                if args.random:
                    action = rng.uniform(-1.0, 1.0, env.action_dim)
                    _, _, terminated, truncated, causes = env.step(action)
                else:
                    # No policy here, so the arm holds its pose: the physics
                    # moves on without a command.
                    _, _, terminated, truncated, causes = env.step_idle()
                viewer.sync()
                step += 1
                if terminated or truncated:
                    ended = [name for name, hit in causes.items() if hit] or ["time_limit"]
                    print(f"step {step:5d} | episode ended: {', '.join(ended)}", flush=True)
                    # A step never resets, so the next episode gets a newly
                    # drawn scene and an explicit reset.
                    env.randomize_scene()
                    env.reset()
                remaining = policy_step - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
