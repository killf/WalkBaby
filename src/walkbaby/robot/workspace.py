"""Workspace: the table, the box beside the target, the scene cameras and the cubes.

The table, the box and both scene cameras live in one fixed body, attached to
the scene with the prefix ``workspace/``. The cubes are separate free-floating
bodies, because the task randomizes their pose on every reset.
"""

from pathlib import Path

import mujoco

WORKSPACE_XML: Path = Path(__file__).parent / "workspace.xml"
assert WORKSPACE_XML.exists(), f"missing workspace model: {WORKSPACE_XML}"

ENTITY_PREFIX = "workspace"
"""Prefix the workspace's elements carry in the assembled scene."""

WORKSPACE_BODY = "workspace"
"""The body that holds the table, the box and the two scene cameras."""

##
# Geometry. The table surface is the plane the arm stands on; the floor plane
# sits TABLE_HEIGHT below it.
##

TABLE_HEIGHT = 0.75
"""Height of the table surface above the floor, in metres."""

BOX_CENTER = (0.19, 0.07)
"""Box centre on the table, in metres, in the arm's base frame."""

BOX_INNER = 0.090
"""Inner width of the box."""

BOX_RIM = 0.035
"""Rim height above the box floor."""

BOX_FLOOR = 0.004
"""Thickness of the box floor."""

BOX_TOP = BOX_FLOOR + BOX_RIM
"""Height of the rim's top edge above the table."""

CUBE_SIZE = 0.030
"""Edge length of the target and distractor cubes."""

CUBE_MASS = 0.010
"""Cube mass. LeRobot uses 10 g for its 30 mm wooden cube; measure the real one."""

CUBE_SPAWN = (0.17, -0.07)
"""Default spawn of the target cube on the table, in the arm's base frame."""

CUBE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "target_cube": (0.85, 0.15, 0.12, 1.0),
    "green_cube": (0.20, 0.75, 0.25, 1.0),
    "blue_cube": (0.15, 0.35, 0.95, 1.0),
    "yellow_cube": (1.00, 0.85, 0.12, 1.0),
}

TARGET_CUBE = "target_cube"
DISTRACTOR_CUBES: tuple[str, ...] = ("green_cube", "blue_cube", "yellow_cube")
ALL_CUBES: tuple[str, ...] = (TARGET_CUBE, *DISTRACTOR_CUBES)

CUBE_BODY = "cube"
"""The body name every cube spec uses; the scene prefixes it with the cube's name."""

# Distractor spawns, kept clear of the target, the box and the arm's swing.
DISTRACTOR_SPAWNS: dict[str, tuple[float, float]] = {
    "green_cube": (0.06, 0.26),
    "blue_cube": (0.13, 0.28),
    "yellow_cube": (0.32, -0.20),
}

CUBE_SPAWNS: dict[str, tuple[float, float]] = {
    TARGET_CUBE: CUBE_SPAWN,
    **DISTRACTOR_SPAWNS,
}


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(WORKSPACE_XML))


def get_cube_spec(
    rgba: tuple[float, float, float, float],
    size: float = CUBE_SIZE,
    mass: float = CUBE_MASS,
) -> mujoco.MjSpec:
    """Free-floating cube. Its body is named ``cube`` and its geom ``cube_geom``."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=CUBE_BODY)
    body.add_freejoint(name="cube_joint")
    body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(size / 2.0,) * 3,
        mass=mass,
        rgba=rgba,
        condim=6,
        friction=(1.0, 0.005, 0.0001),
    )
    return spec


def cube_spawn_pos(cube: str) -> tuple[float, float, float]:
    """World position a cube rests at when it is spawned at its default spot."""
    x, y = CUBE_SPAWNS[cube]
    return (x, y, TABLE_HEIGHT + CUBE_SIZE / 2.0)


def name(element: str) -> str:
    """The workspace's element name as it appears in the assembled scene."""
    return f"{ENTITY_PREFIX}/{element}"


def cube_body_name(cube: str) -> str:
    """A cube's body name in the assembled scene."""
    return f"{cube}/{CUBE_BODY}"


def cube_geom_name(cube: str) -> str:
    """A cube's geom name in the assembled scene."""
    return f"{cube}/cube_geom"
