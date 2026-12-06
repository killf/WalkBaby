"""Assemble the pick-cube scene into a single MJCF and compile it.

One model holds everything: the arm, the workspace and the four cubes, in the
world frame. There are no per-environment offsets, so the environment frame is
the world frame and every reward can be written against world coordinates.

Entity elements keep the ``entity/name`` naming (``robot/wrist_cam``,
``target_cube/cube``) because the specs are attached with those prefixes; the
task code selects joints, geoms, bodies and cameras by name.
"""

from __future__ import annotations

import mujoco
import numpy as np

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws

PHYSICS_TIMESTEP = 1.0 / 240.0
SOLVER_ITERATIONS = 10
LS_ITERATIONS = 20
IMPRATIO = 10

FLOOR_RGBA = (0.35, 0.35, 0.38, 1.0)
"""Floor colour. The plane gives the wrist camera a background instead of black."""

_REDUCE_MAXFORCE = 2
"""``reduce="maxforce"`` in the XML reference; the spec takes it as an int."""

GRASP_SENSOR_PREFIX = "grasp_contact"
COLLISION_SENSOR_PREFIX = "collision_contact"

RENDER_GROUP_ALWAYS = 0
"""Geoms drawn for every environment: the workspace, the cubes, the floor and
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



def gripper_subtree_bodies(spec: mujoco.MjSpec) -> tuple[str, ...]:
    """The gripper body and every body below it, by scene name.

    A contact sensor in a spec matches one body and cannot express a subtree,
    so the subtree is covered with one sensor per body.
    """
    gripper = spec.body(so101.name(so101.GRIPPER_BODY))
    assert gripper is not None, "the arm spec has no gripper body"
    names = [gripper.name, *(body.name for body in gripper.find_all("body"))]
    return tuple(dict.fromkeys(names))


def build_spec() -> mujoco.MjSpec:
    """The whole scene as one spec: arm, workspace, cubes and contact sensors.

    ``MjSpec.attach`` resolves option conflicts in favour of the parent, so
    every solver option the task depends on is set explicitly here; leaving
    them out silently falls back to MuJoCo's defaults.
    """
    spec = mujoco.MjSpec()

    arm_frame = spec.worldbody.add_frame(pos=so101.ARM_BASE_POS)
    spec.attach(so101.get_spec(), prefix=f"{so101.ENTITY_PREFIX}/", frame=arm_frame)

    workspace_frame = spec.worldbody.add_frame(pos=(0.0, 0.0, ws.TABLE_HEIGHT))
    spec.attach(ws.get_spec(), prefix=f"{ws.ENTITY_PREFIX}/", frame=workspace_frame)

    for cube in ws.ALL_CUBES:
        frame = spec.worldbody.add_frame(pos=ws.cube_spawn_pos(cube))
        spec.attach(ws.get_cube_spec(ws.CUBE_COLORS[cube]), prefix=f"{cube}/", frame=frame)

    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 1.0),
        rgba=FLOOR_RGBA,
    )

    for body in gripper_subtree_bodies(spec):
        suffix = body.rsplit("/", 1)[-1]
        _add_contact_sensor(
            spec,
            name=f"{GRASP_SENSOR_PREFIX}_{suffix}",
            body=body,
            other=ws.cube_body_name(ws.TARGET_CUBE),
            data=mujoco.mjtConDataField.mjCONDATA_FOUND,
        )
        _add_contact_sensor(
            spec,
            name=f"{COLLISION_SENSOR_PREFIX}_{suffix}",
            body=body,
            other=ws.name(ws.WORKSPACE_BODY),
            data=mujoco.mjtConDataField.mjCONDATA_FORCE,
        )

    spec.option.timestep = PHYSICS_TIMESTEP
    spec.option.iterations = SOLVER_ITERATIONS
    spec.option.ls_iterations = LS_ITERATIONS
    spec.option.impratio = IMPRATIO
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return spec


def _add_contact_sensor(
    spec: mujoco.MjSpec,
    name: str,
    body: str,
    other: str,
    data: mujoco.mjtConDataField,
) -> None:
    """A one-slot contact sensor between one gripper body and ``other``.

    The sensors are evaluated inside the batched step, so reading contacts
    costs nothing in Python; scanning ``data.contact`` per environment would.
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


def compile_scene() -> mujoco.MjModel:
    """Compile the scene once per process; every simulation shares this model."""
    model = build_spec().compile()
    assign_render_groups(model)
    return model
