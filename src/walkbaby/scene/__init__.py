"""跨任务复用的 MuJoCo 场景工具。"""

import colorsys

import mujoco
import numpy as np

RGBA = tuple[float, float, float, float]
"""颜色：红、绿、蓝、透明度。"""

RENDER_GROUP_HIDDEN = 3  # 碰撞 geom 所在的 group。相机永远不画它。


def id_of(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    assert index >= 0, f"场景里没有叫 {name!r} 的元素"
    return index


def shift_hue(color: RGBA, degrees: float) -> RGBA:
    """旋转一个颜色的色相，饱和度和明度保持不变。"""
    hue, saturation, value = colorsys.rgb_to_hsv(*color[:3])
    red, green, blue = colorsys.hsv_to_rgb((hue + degrees / 360.0) % 1.0, saturation, value)
    return (red, green, blue, color[3])


class CameraRenderer:
    """一个固定相机，画的是场景的实时状态。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, camera: str, height: int, width: int):
        self.data = data
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = camera
        self.option = mujoco.MjvOption()
        self.option.geomgroup[RENDER_GROUP_HIDDEN] = 0

    def render(self) -> np.ndarray:
        """相机看到的画面，RGB，形状 ``(height, width, 3)``。"""
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.option)
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()
