"""任务定义起点、奖励和目标；环境提供物理步进和观测。"""

from abc import ABC
from abc import abstractmethod


class Task(ABC):
    @abstractmethod
    def initial(self) -> None:
        """独立运行的起点；同一回合的任务切换不调用它。"""
