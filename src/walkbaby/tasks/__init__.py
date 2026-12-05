"""Task registration.

mjlab imports this module through the ``mjlab.tasks`` entry point declared in
``pyproject.toml``, so every ``register_mjlab_task`` call below runs before
``train`` / ``play`` / ``list-envs`` resolve a task id.
"""

from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .pick_cube_env_cfg import (
    make_pick_cube_env_cfg,
    pick_cube_ppo_runner_cfg,
)

# The LeKiwi embodiment (arm + omni base) is registered once the base MJCF
# exists; see docs/project-structure.md D4.

register_mjlab_task(
    task_id="WalkBaby-PickCube-ArmOnly",
    env_cfg=make_pick_cube_env_cfg(),
    play_env_cfg=make_pick_cube_env_cfg(play=True),
    rl_cfg=pick_cube_ppo_runner_cfg(),
    runner_cls=ManipulationOnPolicyRunner,
)
