"""ACT 采样与评估共用的观测、距离和成功场景记录。"""
import json
from pathlib import Path

import numpy as np

from walkbaby.model import to_tensors


class SuccessPool:
    """只保存成功场景的种子。复习时从初始姿态使用当前策略重新采样。"""

    def __init__(self, out: Path, seed: int, rate: float, source: Path | None = None):
        if not 0 <= rate <= 1:
            raise ValueError("success_replay_rate 必须在 [0, 1] 内")
        self.path = out / "success_pool.json"
        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.seeds: list[int] = []
        if source is not None:
            seeds = json.loads(source.read_text())["seeds"]
            if not isinstance(seeds, list) or not all(type(n) is int and n >= 0 for n in seeds):
                raise ValueError("成功池中的种子必须是非负整数")
            self.seeds = list(dict.fromkeys(seeds))
        self._save()

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"seeds": self.seeds}, indent=2) + "\n")
        tmp.replace(self.path)

    def add(self, scene_seed: int):
        if scene_seed not in self.seeds:
            self.seeds.append(scene_seed)
            self._save()

    def choose(self, fresh_seed: int) -> tuple[int, bool]:
        if self.seeds and self.rng.random() < self.rate:
            return self.seeds[int(self.rng.integers(len(self.seeds)))], True
        return fresh_seed, False


def observe(env, device):
    return to_tensors(env._observe(), env.render(), env.target_color, device)


def distance_mm(env):
    tip = (env.d.geom("fixed_jaw_sph_tip1").xpos + env.d.geom("moving_jaw_sph_tip1").xpos) / 2
    return float(np.linalg.norm(tip - env.d.body(env.target_color).xpos) * 1000)
