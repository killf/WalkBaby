"""Assemble the scene from a configuration and compile it.

One model holds everything: the arm, the workspace, the floor and the cubes, in
the world frame. There are no per-environment offsets, so the environment frame
is the world frame and every reward can be written against world coordinates.

Every geometric and visual property of the scene is a field of
:class:`SceneConfig`: the table, the box, the floor, the cubes and the arm's
colour. The same task can therefore be built at another size, colour or layout
without touching this module, and :class:`RandomizationConfig` says how far the
environment may drift from one episode to the next. The drift is applied to the
compiled model in place, so the environment owns the randomization and this
module only knows how to write it.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from walkbaby.scene import bin
from walkbaby.scene import ground
from walkbaby.scene import so101
from walkbaby.scene.bin import BinSpec

PHYSICS_TIMESTEP = 1.0 / 240.0
SOLVER_ITERATIONS = 10
LS_ITERATIONS = 20
IMPRATIO = 10

GRASP_SENSOR_PREFIX = "grasp_contact"
COLLISION_SENSOR_PREFIX = "collision_contact"

WORKSPACE_ENTITY = "workspace"
WORKSPACE_BODY = "workspace"
TABLE_GEOM = "table"

CUBE_BODY = "cube"
CUBE_GEOM = "cube_geom"
CUBE_JOINT = "cube_joint"

RENDER_GROUP_ALWAYS = 0
"""Geoms drawn for every frame: the workspace, the cubes, the floor and
everything at or below the camera body."""

RENDER_GROUP_HIDDEN = 3
"""Collision-only geoms; the renderer never draws this group."""

RENDER_BUCKETS = {1: 1, 2: 2, 3: 4}
"""``{steps above the camera body: render group}`` for the arm's visual geoms.

The wrist camera sees the gripper and the table, and almost never the links
behind it, but MuJoCo draws every mesh in the scene regardless of the view
frustum. Splitting the arm into buckets lets the renderer hide the links that
cannot reach the picture, which is most of the 400k triangles in the scene.
"""

RENDER_BUCKET_FARTHEST = 5
"""Bucket for every link four or more steps above the camera body."""

_REDUCE_MAXFORCE = 2
"""``reduce="maxforce"`` in the XML reference; the spec takes it as an int."""


##
# Scene description.
##


@dataclass(frozen=True)
class CubeSpec:
    """One cube: how big it is, what colour it is and where it sits.

    ``position_range`` is the half-width of the box the cube's spawn point is
    drawn from and ``yaw_range`` the range of its heading, in radians. Both are
    zero for a cube that must not move.
    """

    name: str
    size: float = 0.030
    color: tuple[float, float, float, float] = (0.85, 0.15, 0.12, 1.0)
    position: tuple[float, float] = (0.17, -0.07)
    position_range: tuple[float, float] = (0.0, 0.0)
    yaw_range: tuple[float, float] = (0.0, 0.0)
    mass: float = 0.010


DEFAULT_CUBES: tuple[CubeSpec, ...] = (
    CubeSpec(
        name="target_cube",
        color=(0.85, 0.15, 0.12, 1.0),
        position=(0.17, -0.07),
        position_range=(0.03, 0.03),
        yaw_range=(-0.35, 0.35),
    ),
    CubeSpec(
        name="green_cube",
        color=(0.20, 0.75, 0.25, 1.0),
        position=(0.06, 0.26),
        position_range=(0.04, 0.04),
        yaw_range=(-3.14, 3.14),
    ),
    CubeSpec(
        name="blue_cube",
        color=(0.15, 0.35, 0.95, 1.0),
        position=(0.13, 0.28),
        position_range=(0.04, 0.04),
        yaw_range=(-3.14, 3.14),
    ),
    CubeSpec(
        name="yellow_cube",
        color=(1.00, 0.85, 0.12, 1.0),
        position=(0.32, -0.20),
        position_range=(0.04, 0.04),
        yaw_range=(-3.14, 3.14),
    ),
)
"""The task's four cubes: the target and the three distractors."""


@dataclass(frozen=True)
class SceneConfig:
    """Everything the compiled scene is made of."""

    table_height: float = 0.75
    table_position: tuple[float, float] = (0.20, 0.0)
    table_size: tuple[float, float, float] = (0.40, 0.40, 0.015)
    table_color: tuple[float, float, float, float] = (0.80, 0.72, 0.60, 1.0)
    bin: BinSpec = BinSpec()
    ground_style: str = "concrete"
    """Which of :data:`walkbaby.scene.ground.STYLES` the ground is built in."""
    cubes: tuple[CubeSpec, ...] = DEFAULT_CUBES
    target: str = "target_cube"
    robot_color: tuple[float, float, float, float] | None = None
    image_size: tuple[int, int] = (128, 96)
    """Wrist camera render size, 3:4 to match the real wrist camera (480x640)."""

    def cube(self, name: str) -> CubeSpec:
        """The spec of one cube, by name."""
        for cube in self.cubes:
            if cube.name == name:
                return cube
        raise KeyError(f"no cube named {name!r}")

    @property
    def arm_base(self) -> tuple[float, float, float]:
        """Where the arm is bolted to the table."""
        return (0.0, 0.0, self.table_height)

    def cube_body(self, name: str) -> str:
        """A cube's body name in the assembled scene."""
        return f"{name}/{CUBE_BODY}"

    def cube_geom(self, name: str) -> str:
        """A cube's geom name in the assembled scene."""
        return f"{name}/{CUBE_GEOM}"


@dataclass(frozen=True)
class RandomizationConfig:
    """How far the scene may drift from one episode to the next.

    Every field is either ``None``, which keeps the nominal value, or a range
    the environment samples from. The ranges are in the unit of the parameter:
    metres for positions and sizes, degrees for hues.
    """

    cube_size: tuple[float, float] | None = None
    cube_hue: tuple[float, float] | None = None
    bin_position: float | None = None
    """How far the bin may drift from its spot, in metres; both axes move."""
    bin_size: tuple[float, float] | None = None
    bin_hue: tuple[float, float] | None = None
    bin_design: tuple[str, ...] | None = None
    """Which bin designs the scene may switch between."""
    ground_style: tuple[str, ...] | None = None
    """Which ground styles the scene may switch between."""
    robot_hue: tuple[float, float] | None = None


##
# Building the scene.
##


def build_model(config: SceneConfig) -> mujoco.MjModel:
    """The whole scene as one compiled model.

    The arm comes from the Menagerie model, the workspace and the cubes are
    built from the configuration, and the contact sensors that measure the
    grasp and the collisions are added here. ``MjSpec.attach`` resolves option
    conflicts in favour of the parent, so every solver option the task depends
    on is set explicitly.
    """
    spec = mujoco.MjSpec()

    arm_frame = spec.worldbody.add_frame(pos=(0.0, 0.0, config.table_height))
    spec.attach(so101.get_spec(), prefix=f"{so101.ENTITY_PREFIX}/", frame=arm_frame)

    workspace_frame = spec.worldbody.add_frame(pos=(0.0, 0.0, config.table_height))
    spec.attach(_workspace_spec(config), prefix=f"{WORKSPACE_ENTITY}/", frame=workspace_frame)

    for cube in config.cubes:
        frame = spec.worldbody.add_frame(
            pos=(cube.position[0], cube.position[1], config.table_height + cube.size / 2.0)
        )
        spec.attach(_cube_spec(cube), prefix=f"{cube.name}/", frame=frame)

    # The ground the whole scene stands on.
    ground.add_to(spec, config.ground_style)

    # Every bin design is compiled in, so the environment can switch between
    # them without rebuilding the scene.
    bin_frame = spec.worldbody.add_frame(pos=(0.0, 0.0, config.table_height))
    for design, design_spec in bin.get_specs(config.bin):
        spec.attach(design_spec, prefix=bin.prefix(design), frame=bin_frame)

    for body in _gripper_subtree_bodies(spec):
        suffix = body.rsplit("/", 1)[-1]
        _add_contact_sensor(
            spec,
            name=f"{GRASP_SENSOR_PREFIX}_{suffix}",
            body=body,
            other=config.cube_body(config.target),
            data=mujoco.mjtConDataField.mjCONDATA_FOUND,
        )
        _add_contact_sensor(
            spec,
            name=f"{COLLISION_SENSOR_PREFIX}_{suffix}",
            body=body,
            other=f"{WORKSPACE_ENTITY}/{WORKSPACE_BODY}",
            data=mujoco.mjtConDataField.mjCONDATA_FORCE,
        )

    spec.option.timestep = PHYSICS_TIMESTEP
    spec.option.iterations = SOLVER_ITERATIONS
    spec.option.ls_iterations = LS_ITERATIONS
    spec.option.impratio = IMPRATIO
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    model = spec.compile()
    ground.bind_textures(model)
    bin.set_active(model, config.bin, config.table_height)
    assign_render_groups(model)
    if config.robot_color is not None:
        set_robot_color(model, config.robot_color)
    return model


def _workspace_spec(config: SceneConfig) -> mujoco.MjSpec:
    """The table and the two scene cameras, as one body."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=WORKSPACE_BODY)

    half_thickness = config.table_size[2]
    body.add_geom(
        name=TABLE_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=config.table_size,
        pos=(config.table_position[0], config.table_position[1], -half_thickness),
        rgba=config.table_color,
    )

    # The wrist camera comes from the arm model itself.
    body.add_camera(name="front", pos=(0.5, 0.0, 0.2), xyaxes=(0.0, 1.0, 0.0, -0.493, 0.0, 0.87), fovy=60)
    body.add_camera(name="top", pos=(0.2, 0.0, 0.48), xyaxes=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0), fovy=60)
    return spec


def _cube_spec(cube: CubeSpec) -> mujoco.MjSpec:
    """A free-floating cube. Its body is named ``cube`` and its geom ``cube_geom``."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=CUBE_BODY)
    body.add_freejoint(name="cube_joint")
    body.add_geom(
        name=CUBE_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(cube.size / 2.0,) * 3,
        mass=cube.mass,
        rgba=cube.color,
        condim=6,
        friction=(1.0, 0.005, 0.0001),
    )
    return spec


def _gripper_subtree_bodies(spec: mujoco.MjSpec) -> tuple[str, ...]:
    """The gripper body and every body below it, by scene name.

    A contact sensor in a spec matches one body and cannot express a subtree,
    so the subtree is covered with one sensor per body.
    """
    gripper = spec.body(so101.name(so101.GRIPPER_BODY))
    assert gripper is not None, "the arm spec has no gripper body"
    names = [gripper.name, *(body.name for body in gripper.find_all("body"))]
    return tuple(dict.fromkeys(names))


def _add_contact_sensor(
    spec: mujoco.MjSpec,
    name: str,
    body: str,
    other: str,
    data: mujoco.mjtConDataField,
) -> None:
    """A one-slot contact sensor between one gripper body and ``other``.

    Reading the contacts through the sensors costs nothing in Python; scanning
    ``data.contact`` per step would.
    """
    spec.add_sensor(
        name=name,
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=body,
        reftype=mujoco.mjtObj.mjOBJ_BODY,
        refname=other,
        intprm=[1 << int(data), _REDUCE_MAXFORCE, 1],
    )


def assign_render_groups(model: mujoco.MjModel) -> None:
    """Sort the visual geoms into render buckets, in place.

    Collision geoms keep their own group so they stay out of every picture.
    """
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, so101.name("wrist_cam"))
    assert camera_id >= 0, "the scene has no wrist camera"
    camera_body = model.cam_bodyid[camera_id]

    steps = np.zeros(model.nbody, dtype=int)
    body, count = camera_body, 0
    while body != 0:
        parent = model.body_parentid[body]
        if parent == 0:
            break
        body = parent
        count += 1
        steps[body] = count

    hidden = model.geom_group >= RENDER_GROUP_HIDDEN
    model.geom_group[hidden] = RENDER_GROUP_HIDDEN

    visual = ~hidden
    level = steps[model.geom_bodyid]
    group = np.full(model.ngeom, RENDER_GROUP_ALWAYS, dtype=int)
    for up, bucket in RENDER_BUCKETS.items():
        group[visual & (level == up)] = bucket
    group[visual & (level > max(RENDER_BUCKETS))] = RENDER_BUCKET_FARTHEST
    model.geom_group[visual] = group[visual]


##
# Rewriting the compiled model.
#
# The environment randomizes the scene by writing these fields, so every write
# is absolute: a second reset cannot accumulate on top of the first.
##


def set_cube_size(model: mujoco.MjModel, cube: CubeSpec) -> None:
    """Resize one cube in place.

    The cube keeps its mass; only its inertia follows the new size, so the
    simulation stays consistent with the geometry the policy sees.
    """
    geom = _geom_id(model, f"{cube.name}/{CUBE_GEOM}")
    model.geom_size[geom] = (cube.size / 2.0,) * 3
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{cube.name}/{CUBE_BODY}")
    assert body >= 0, f"no body named {cube.name}/{CUBE_BODY}"
    # A box of side ``size`` and mass ``m`` has an inertia of m * size^2 / 6.
    model.body_inertia[body] = cube.mass * cube.size**2 / 6.0


def set_cube_color(model: mujoco.MjModel, cube: CubeSpec) -> None:
    """Repaint one cube in place."""
    model.geom_rgba[_geom_id(model, f"{cube.name}/{CUBE_GEOM}")] = cube.color


def set_robot_color(model: mujoco.MjModel, rgba: tuple[float, float, float, float]) -> None:
    """Repaint every material the arm's visible geoms use."""
    for material in arm_materials(model):
        model.mat_rgba[material] = rgba


def arm_materials(model: mujoco.MjModel) -> list[int]:
    """The materials the arm's visible geoms use, in model order."""
    found: set[int] = set()
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if not name.startswith(f"{so101.ENTITY_PREFIX}/"):
            continue
        if model.geom_group[geom] == RENDER_GROUP_HIDDEN:
            continue
        material = int(model.geom_matid[geom])
        if material >= 0:
            found.add(material)
    return sorted(found)


def shift_hue(
    color: tuple[float, float, float, float], degrees: float
) -> tuple[float, float, float, float]:
    """Rotate a colour's hue, keeping its saturation and its value."""
    hue, saturation, value = _rgb_to_hsv(np.array(color[:3], dtype=np.float64))
    hue = (hue + degrees / 360.0) % 1.0
    rgb = _hsv_to_rgb(np.array([hue, saturation, value]))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(color[3]))


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] -> hue in [0, 1), saturation and value in [0, 1]."""
    maximum = rgb.max()
    minimum = rgb.min()
    delta = maximum - minimum
    saturation = 0.0 if maximum <= 0.0 else delta / maximum
    if delta <= 0.0:
        hue = 0.0
    elif maximum == rgb[0]:
        hue = ((rgb[1] - rgb[2]) / delta) % 6.0
    elif maximum == rgb[1]:
        hue = (rgb[2] - rgb[0]) / delta + 2.0
    else:
        hue = (rgb[0] - rgb[1]) / delta + 4.0
    return np.array([hue / 6.0, saturation, maximum])


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Hue in [0, 1), saturation and value in [0, 1] -> RGB in [0, 1]."""
    hue, saturation, value = hsv
    sector = int(hue * 6.0) % 6
    fraction = hue * 6.0 - int(hue * 6.0)
    p = value * (1.0 - saturation)
    q = value * (1.0 - saturation * fraction)
    t = value * (1.0 - saturation * (1.0 - fraction))
    return np.array([
        [value, t, p],
        [q, value, p],
        [p, value, t],
        [p, q, value],
        [t, p, value],
        [value, p, q],
    ][sector])


def _geom_id(model: mujoco.MjModel, name: str) -> int:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0, f"no geom named {name!r} in the scene"
    return geom
