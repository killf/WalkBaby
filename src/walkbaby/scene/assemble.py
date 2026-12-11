"""Assemble the scene from a configuration and compile it.

One model holds everything: the arm, the floor, the trash can and the cube, in the
world frame. There are no per-environment offsets, so the environment frame is
the world frame and every reward can be written against world coordinates.

Every geometric and visual property of the scene is a field of
:class:`SceneConfig`: the floor, the trash can, the cube and the arm's colour. The
same task can therefore be built at another size, colour or layout without
touching this module, and :class:`RandomizationConfig` says how far the
environment may drift from one scene to the next. The drift is applied to the
compiled model in place, so the environment owns the randomization and this
module only knows how to write it.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import mujoco
import numpy as np

from walkbaby.scene import ground
from walkbaby.scene import so101
from walkbaby.scene import trash
from walkbaby.scene.trash import TrashSpec

PHYSICS_TIMESTEP = 1.0 / 240.0
SOLVER_ITERATIONS = 10
LS_ITERATIONS = 20
IMPRATIO = 10

GRASP_SENSOR_PREFIX = "grasp_contact"
COLLISION_SENSOR_PREFIX = "collision_contact"

CUBE_BODY = "cube"
CUBE_GEOM = "cube_geom"
CUBE_JOINT = "cube_joint"

RENDER_GROUP_ALWAYS = 0
"""Geoms drawn for every frame: the cubes, the floor and everything at or
below the camera body."""

RENDER_GROUP_HIDDEN = 3
"""Collision-only geoms; the renderer never draws this group."""

RENDER_BUCKETS = {1: 1, 2: 2, 3: 4}
"""``{steps above the camera body: render group}`` for the arm's visual geoms.

The wrist camera sees the gripper and the floor, and almost never the links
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
    """One cube: how big it is, what colour it is and where the scene puts it.

    ``position`` is where the scene builds the cube; the task redraws it, and
    the cube's colour, whenever it draws a new scene.
    """

    name: str
    size: float = 0.030
    color: tuple[float, float, float, float] = (0.85, 0.15, 0.12, 1.0)
    position: tuple[float, float] = (0.17, -0.07)
    mass: float = 0.010


DEFAULT_CUBE = CubeSpec(
    name="target_cube",
    color=(0.85, 0.15, 0.12, 1.0),
    position=(0.17, -0.07),
)
"""The task's one cube. Its colour and its position are redrawn whenever the
scene is drawn."""


@dataclass(frozen=True)
class SceneConfig:
    """Everything the compiled scene is made of.

    The arm, the cube and the trash can stand on the floor, so the floor is the
    workspace and the arm's base is the world origin.
    """

    trash: TrashSpec = TrashSpec()
    ground_style: str = "concrete"
    """Which of :data:`walkbaby.scene.ground.STYLES` the ground is built in."""
    cube: CubeSpec = DEFAULT_CUBE
    robot_color: tuple[float, float, float, float] | None = None
    image_size: tuple[int, int] = (128, 96)
    """Wrist camera render size, 3:4 to match the real wrist camera (480x640)."""

    def cube_body(self) -> str:
        """The cube's body name in the assembled scene."""
        return f"{self.cube.name}/{CUBE_BODY}"


@dataclass(frozen=True)
class RandomizationConfig:
    """How far the scene may drift from one scene to the next.

    Every field is either ``None``, which keeps the nominal value, or a range
    the environment samples from. The ranges are in the unit of the parameter:
    metres for positions and sizes, degrees for hues.
    """

    cube_size: tuple[float, float] | None = None
    trash_size: tuple[float, float] | None = None
    trash_hue: tuple[float, float] | None = None
    ground_style: tuple[str, ...] | None = None
    """Which ground styles the scene may switch between."""
    robot_hue: tuple[float, float] | None = None


##
# Building the scene.
##


def build_model(config: SceneConfig) -> mujoco.MjModel:
    """The whole scene as one compiled model.

    The arm comes from the Menagerie model, the cubes are built from the
    configuration, and the contact sensors that measure the grasp and the
    collisions are added here. ``MjSpec.attach`` resolves option conflicts in
    favour of the parent, so every solver option the task depends on is set
    explicitly.
    """
    spec = mujoco.MjSpec()

    # The arm and the trash can stand on the floor, at the world origin.
    floor_frame = spec.worldbody.add_frame()
    spec.attach(so101.get_spec(), prefix=f"{so101.ENTITY_PREFIX}/", frame=floor_frame)

    cube = config.cube
    frame = spec.worldbody.add_frame(pos=(cube.position[0], cube.position[1], cube.size / 2.0))
    spec.attach(_cube_spec(cube), prefix=f"{cube.name}/", frame=frame)

    # The ground the whole scene stands on.
    ground.add_to(spec, config.ground_style)

    # The room's light: a broad panel overhead and a soft fill from the side.
    # Without them the scene is lit by the viewer's headlight alone, which
    # leaves the photographs of the floor and the trash can looking like a
    # dark void.
    spec.worldbody.add_light(
        pos=(0.20, 0.0, 2.0),
        dir=(0.0, 0.0, -1.0),
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=(0.55, 0.55, 0.55),
        specular=(0.25, 0.25, 0.25),
        castshadow=True,
    )
    spec.worldbody.add_light(
        pos=(-0.60, 0.90, 1.30),
        dir=(0.5, -0.7, -0.5),
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=(0.25, 0.25, 0.25),
        specular=(0.10, 0.10, 0.10),
    )
    spec.visual.headlight.ambient = (0.25, 0.25, 0.25)

    spec.attach(
        trash.get_spec(config.trash), prefix=trash.prefix(config.trash.design), frame=floor_frame
    )

    # The trash can's surface is added to the scene's own spec: a spec that
    # carries textures cannot be attached.
    trash.add_material(spec)

    for body in _gripper_subtree_bodies(spec):
        suffix = body.rsplit("/", 1)[-1]
        _add_contact_sensor(
            spec,
            name=f"{GRASP_SENSOR_PREFIX}_{suffix}",
            body=body,
            other=config.cube_body(),
            data=mujoco.mjtConDataField.mjCONDATA_FOUND,
        )
        _add_contact_sensor(
            spec,
            name=f"{COLLISION_SENSOR_PREFIX}_{suffix}",
            body=body,
            # The floor is the workspace, so the gripper touching it is the
            # collision the task measures.
            other="world",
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
    trash.bind_material(model, config.trash.design)
    trash.set_position(model, config.trash)
    assign_render_groups(model)
    if config.robot_color is not None:
        set_robot_color(model, config.robot_color)
    return model


def _cube_spec(cube: CubeSpec) -> mujoco.MjSpec:
    """A free-floating cube. Its body is named ``cube`` and its geom ``cube_geom``."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=CUBE_BODY)
    body.add_freejoint(name=CUBE_JOINT)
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
# is absolute: a second draw cannot accumulate on top of the first.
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
    hue, saturation, value = colorsys.rgb_to_hsv(*color[:3])
    red, green, blue = colorsys.hsv_to_rgb((hue + degrees / 360.0) % 1.0, saturation, value)
    return (red, green, blue, color[3])


def _geom_id(model: mujoco.MjModel, name: str) -> int:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0, f"no geom named {name!r} in the scene"
    return geom
