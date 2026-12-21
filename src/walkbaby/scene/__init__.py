"""场景：一个 MJCF 文件，加上把参数写进它的 Python。

``pick_cube.xml`` 就是场景——机械臂、地面、立方体、垃圾桶、传感器和每一个求解器选项
——MuJoCo 自己就能加载它。这里剩下的部分把一次运行的参数写成编译好的模型里的绝对值，
所以第二次抽取不会在第一次的基础上漂移。
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from walkbaby.scene.so101 import ARM_BODY

SCENE_XML: Path = Path(__file__).parent / "pick_cube.xml"  # 场景本身。MuJoCo 可以单独加载它。

CUBE_BODY = "cube"
CUBE_GEOM = "cube_geom"
CUBE_JOINT = "cube_joint"
TRASH_BODY = "trash"
TRASH_JOINT = "trash_joint"
GROUND_GEOM = "ground_floor"
GROUND_PREFIX = "ground_"

COLLISION_SENSOR_PREFIX = "collision_contact"

RGBA = tuple[float, float, float, float]
"""颜色：红、绿、蓝、透明度。"""

RENDER_GROUP_HIDDEN = 3  # 碰撞 geom 所在的 group。相机永远不画它。

STYLES: tuple[str, ...] = (
    "concrete",
    "wood",
    "tile",
    "marble",
    "carpet",
    "asphalt",
    "grass",
    "steel",
    "rubber",
    "epoxy",
)
"""十种地面样式。它们全都编译进了模型。"""


@dataclass(frozen=True)
class CubeSpec:
    """立方体：尺寸、质量、颜色和它站在哪。"""

    size: float = 0.020
    """边长，单位米。20 mm 是这只夹爪能稳夹的尺寸：实测小于它会被挤掉，大于它就
    卡在棱上夹不稳——30 mm 的立方体只有 1/9 能夹住，20 mm 有 8/9。"""

    mass: float = 0.010
    color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    position: tuple[float, float] = (0.18, -0.10)


@dataclass(frozen=True)
class TrashSpec:
    """垃圾桶：它站在哪、是什么颜色。

    它的几何属于场景文件；``inner`` 只是要一个宽度。
    """

    position: tuple[float, float] = (0.19, 0.07)
    inner: float | None = None
    color: RGBA = (0.48, 0.33, 0.19, 1.0)
    """编织壁的颜色。它故意保持低调，这样立方体无论什么颜色都跳得出来。"""


##
# 建模。
##


def build_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE_XML))


def id_of(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    assert index >= 0, f"场景里没有叫 {name!r} 的元素"
    return index


##
# 写模型。每一笔都是绝对的：第二次抽取不会漂移。
##


def shift_hue(color: RGBA, degrees: float) -> RGBA:
    """旋转一个颜色的色相，饱和度和明度保持不变。"""
    hue, saturation, value = colorsys.rgb_to_hsv(*color[:3])
    red, green, blue = colorsys.hsv_to_rgb((hue + degrees / 360.0) % 1.0, saturation, value)
    return (red, green, blue, color[3])


def _update_box_bounds(model: mujoco.MjModel, body: int) -> None:
    """修改 box 后同步碰撞包围盒。BVH 在惯性坐标系里，子节点编号相对本体。"""
    start = model.body_bvhadr[body]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
    to_inertial = rotation.reshape(3, 3).T
    for node in reversed(range(start, start + model.body_bvhnum[body])):
        geom = model.bvh_nodeid[node]
        bounds = model.bvh_aabb[node]
        if geom >= 0:
            # 立方体和桶的 box 都与各自的 body 轴对齐。
            size = model.geom_size[geom]
            model.geom_aabb[geom, 3:] = size
            model.geom_rbound[geom] = np.linalg.norm(size)
            bounds[:3] = to_inertial @ (model.geom_pos[geom] - model.body_ipos[body])
            bounds[3:] = abs(to_inertial) @ size
        else:
            children = model.bvh_aabb[start + model.bvh_child[node]]
            low = (children[:, :3] - children[:, 3:]).min(axis=0)
            high = (children[:, :3] + children[:, 3:]).max(axis=0)
            bounds[:3], bounds[3:] = (low + high) / 2, (high - low) / 2


def draw_scene(model: mujoco.MjModel, cube: CubeSpec, trash: TrashSpec, style: str, robot_color: RGBA | None) -> None:
    """把一整个场景写进编译好的模型。

    立方体、垃圾桶、地面和机械臂，全是绝对值。换个垃圾桶宽度就是场景文件里那个的
    一个缩放。
    """
    # 立方体。边长 ``size``、质量 ``m`` 的立方体，惯量是 m * size^2 / 6。
    geom = id_of(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE_GEOM)
    model.geom_size[geom] = (cube.size / 2.0,) * 3
    model.geom_rgba[geom] = cube.color
    body = id_of(model, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY)
    model.body_mass[body] = cube.mass
    model.body_inertia[body] = cube.mass * cube.size**2 / 6.0

    _update_box_bounds(model, body)

    # 垃圾桶。MuJoCo 的颜色取自 geom，不是材质。
    width = trash_width(model)
    scale = (trash.inner / width) if trash.inner is not None else 1.0
    for geom in range(model.ngeom):
        if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "").startswith(f"{TRASH_BODY}_"):
            continue
        model.geom_size[geom][:2] *= scale
        model.geom_pos[geom][:2] *= scale
        model.geom_rgba[geom] = trash.color
    body = id_of(model, mujoco.mjtObj.mjOBJ_BODY, TRASH_BODY)
    _update_box_bounds(model, body)
    model.body_pos[body] = (trash.position[0], trash.position[1], 0.0)
    model.body_quat[body] = (1.0, 0.0, 0.0, 0.0)
    # 垃圾桶是自由刚体，它的实时位姿由 qpos 决定：只写 body_pos 什么也不会动。
    # 复位位姿写进 qpos0，复位时再照着它把 qpos 写回去。
    qpos = trash_qpos(model)
    model.qpos0[qpos : qpos + 3] = (trash.position[0], trash.position[1], 0.0)
    model.qpos0[qpos + 3 : qpos + 7] = (1.0, 0.0, 0.0, 0.0)

    # 地面：十种样式全都编译进来了，所以这里只是一次写入。
    assert style in STYLES, f"未知的地面样式 {style!r}"
    material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{GROUND_PREFIX}{style}")
    assert material >= 0, f"场景里没有 {style!r} 地面"
    model.geom_matid[id_of(model, mujoco.mjtObj.mjOBJ_GEOM, GROUND_GEOM)] = material

    # 机械臂：它可见 geom 用到的每一个材质。
    if robot_color is not None:
        for material in _arm_materials(model):
            model.mat_rgba[material] = robot_color


def _is_below(model: mujoco.MjModel, body: int, root: int) -> bool:
    walk = body
    while walk != 0:
        if walk == root:
            return True
        walk = int(model.body_parentid[walk])
    return False


def _arm_materials(model: mujoco.MjModel) -> list[int]:
    """机械臂可见 geom 用到的材质。"""
    root = id_of(model, mujoco.mjtObj.mjOBJ_BODY, ARM_BODY)
    arm = {body for body in range(model.nbody) if _is_below(model, body, root)}
    found: set[int] = set()
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in arm:
            continue
        if model.geom_group[geom] == RENDER_GROUP_HIDDEN:
            continue
        material = int(model.geom_matid[geom])
        if material >= 0:
            found.add(material)
    return sorted(found)


def _trash_geom(name: str) -> str:
    return f"{TRASH_BODY}_{name}"


def trash_qpos(model: mujoco.MjModel) -> int:
    """垃圾桶的自由关节在 qpos 里的起始下标。"""
    joint = id_of(model, mujoco.mjtObj.mjOBJ_JOINT, TRASH_JOINT)
    return int(model.jnt_qposadr[joint])


def trash_width(model: mujoco.MjModel) -> float:
    """垃圾桶的净宽，按模型里的样子算。

    侧壁离中心半个净宽，所以净宽就是两侧壁的位置和厚度之间留出的距离。
    """
    wall = id_of(model, mujoco.mjtObj.mjOBJ_GEOM, _trash_geom("wall_px"))
    return 2.0 * (model.geom_pos[wall][0] - model.geom_size[wall][0])


def trash_bottom(model: mujoco.MjModel) -> float:
    """桶底内表面在桶坐标系里的高度。"""
    floor = model.geom(_trash_geom("floor"))
    return float(floor.pos[2] + floor.size[2])


def trash_top(model: mujoco.MjModel) -> float:
    """垃圾桶四壁上沿的高度，按模型里的样子算。

    这是壁的上沿，不是桶口那圈凸边（rim）的顶面——那圈还要更高一点。判据用它。
    """
    wall = id_of(model, mujoco.mjtObj.mjOBJ_GEOM, _trash_geom("wall_px"))
    return float(model.geom_pos[wall][2] + model.geom_size[wall][2])


##
# 相机。
##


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
