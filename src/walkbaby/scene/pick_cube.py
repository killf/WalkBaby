"""拾取场景的模型与几何。抽样范围和目标选择由任务决定。"""

from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SCENE_XML: Path = Path(__file__).parent / "pick_cube.xml"  # 场景本身。MuJoCo 可以单独加载它。

CUBE_COLORS = {
    "white": (1, 1, 1, 1),
    "red": (1, 0, 0, 1),
    "green": (0, 1, 0, 1),
    "blue": (0, 0, 1, 1),
}


WORKSPACE_PATH: Path = SCENE_XML.with_name("workspace_mask.npy")


@cache
def workspace_mask() -> NDArray[np.bool_]:
    """1 毫米可达网格，索引为 [x_mm, y_mm + 450]。"""
    return np.load(WORKSPACE_PATH, mmap_mode="r")
