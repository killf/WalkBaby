"""SAC V9 按已掌握的技能逐级延长采样窗口。"""
from collections import Counter
from dataclasses import asdict
from dataclasses import dataclass

from walkbaby.tasks.pick_cube import PickCubeEnv


@dataclass(frozen=True)
class Stage:
    min_steps: int
    max_steps: int
    # 每组新场景中，各项指标至少需要达到的比例。
    targets: dict[str, float]


HZ = PickCubeEnv.control_hz
STAGES = (
    Stage((HZ + 1) // 2, HZ, {"seen": 0.50, "end_found": 0.15}),
    Stage(HZ, 2 * HZ, {"end_found": 0.25, "end_near": 0.05}),
    Stage(HZ, 3 * HZ, {"grasped": 0.05, "lifted": 0.01}),
    Stage(HZ, 5 * HZ, {}),
)
BLOCK_SIZE = 100
REQUIRED_BLOCKS = 2


class Curriculum:
    """只在完整回合结束后更新。每组独立计数，复习场景不参与晋级。"""

    def __init__(self, *, long_transport: bool = False):
        self.stages = (*STAGES[:-1], Stage(4 * HZ, 10 * HZ, {})) if long_transport else STAGES
        self.stage = 1
        self.streak = 0
        self.counts = Counter()

    @property
    def current(self) -> Stage:
        return self.stages[self.stage - 1]

    def config(self) -> dict:
        return dict(block_size=BLOCK_SIZE, required_blocks=REQUIRED_BLOCKS,
                    stages=[asdict(stage) for stage in self.stages])

    def record(self, *, end_reason: str, replay: bool, seen: bool, end_progress: float,
               peak_progress: float, lifted: bool) -> dict | None:
        if replay or end_reason == "budget":
            return None
        self.counts["episodes"] += 1
        # 物理失败计入分母，不计技能达成。后续里程碑也满足前置进度要求。
        valid = end_reason in ("timeout", "success")
        self.counts.update(seen=int(valid and seen), end_found=int(valid and end_progress >= 1),
                           end_near=int(valid and end_progress >= 2), grasped=int(valid and peak_progress >= 3),
                           lifted=int(valid and lifted))
        if self.counts["episodes"] < BLOCK_SIZE:
            return None

        targets = self.current.targets
        passed = bool(targets) and all(self.counts[key] / BLOCK_SIZE >= rate for key, rate in targets.items())
        self.streak = self.streak + 1 if passed else 0
        report = dict(stage=self.stage, counts=dict(self.counts), passed=passed if targets else None, streak=self.streak)
        if self.streak == REQUIRED_BLOCKS:
            self.stage += 1
            self.streak = 0
        self.counts.clear()
        report["next_stage"] = self.stage
        return report
