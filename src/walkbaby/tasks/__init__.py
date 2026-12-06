"""Task registry.

``list-envs`` and the training entry points resolve a task id through
:func:`make_env`, so adding a task means adding one entry here.
"""

from __future__ import annotations

from typing import Callable

from walkbaby.tasks.pick_cube import PickCubeEnv

TASK_ID = "WalkBaby-PickCube-ArmOnly"

_TASKS: dict[str, Callable[..., PickCubeEnv]] = {
    TASK_ID: PickCubeEnv,
}


def task_ids() -> tuple[str, ...]:
    """Every registered task id."""
    return tuple(_TASKS)


def make_env(task_id: str, **kwargs) -> PickCubeEnv:
    """Build one task's environment."""
    assert task_id in _TASKS, f"unknown task {task_id!r}; known: {task_ids()}"
    return _TASKS[task_id](**kwargs)
