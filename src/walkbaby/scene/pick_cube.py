"""拾取场景的模型与几何。抽样范围和目标选择由任务决定。"""

from pathlib import Path

SCENE_XML: Path = Path(__file__).parent / "pick_cube.xml"  # 场景本身。MuJoCo 可以单独加载它。

CUBE_COLORS = {
    "white": (1, 1, 1, 1),
    "red": (1, 0, 0, 1),
    "green": (0, 1, 0, 1),
    "blue": (0, 0, 1, 1),
}
