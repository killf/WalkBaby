"""任务定义起点、奖励和目标；环境提供物理步进和观测。"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod


class Task(ABC):
    name: str
    prompt: str
    REWARD_WEIGHTS: dict[str, float]
    goal: tuple[str, float]

    def __init__(self, *args, curriculum=None, **kwargs):
        self.curriculum = curriculum
        self.iteration = 0
        self.progress = 0.0
        super().__init__(*args, **kwargs)
        self.reset()

    @abstractmethod
    def initial(self) -> None:
        """独立运行的起点；同一回合的任务切换不调用它。"""

    @staticmethod
    @abstractmethod
    def rewards(env, diagnostics: dict[str, float]) -> dict[str, float]:
        """当前任务未加权的正奖励。"""

    @classmethod
    def reached(cls, rewards: dict[str, float]) -> bool:
        term, threshold = cls.goal
        return rewards[term] > threshold * cls.REWARD_WEIGHTS[term]

    @property
    def active_task(self) -> type[Task]:
        return self.curriculum.active if self.curriculum is not None else type(self)

    def set_iteration(self, iteration: int, total: int) -> None:
        self.iteration = iteration
        self.progress = iteration / max(total, 1)

    def reset(self, *, seed=None, options=None):
        if self.curriculum is not None:
            self.curriculum.reset_episode()
        self._reset_episode(seed)
        self.active_task.initial(self)
        return self._observe(), {}

    def step(self, action):
        self._command(action)
        return self.step_idle()

    def step_idle(self):
        self._advance()
        task = self.active_task
        diagnostics = self._diagnostics()
        raw = task.rewards(self, diagnostics)
        rewards = {key: raw[key] * weight for key, weight in task.REWARD_WEIGHTS.items()}
        rewards.update(task.penalties(self))
        causes = self._termination_causes()
        terminated = any(causes.values())
        info = {"stage": task.name, "rewards": rewards, "causes": causes, "diagnostics": diagnostics, "reached": task.reached(rewards)}
        if self.curriculum is not None:
            self.curriculum.update(self, info, terminated)
        return self._observe(), float(sum(rewards.values())), terminated, self._step_count >= self.max_episode_steps, info

    def penalties(self) -> dict[str, float]:
        return {}
