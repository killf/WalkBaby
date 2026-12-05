"""Workspace: the table, the box beside the target, the scene cameras and the cubes.

The table, the box and both scene cameras live in one fixed entity so that
mjlab's mocap wrapper places them per environment. The cubes are separate
floating entities, because the task randomizes their pose on every reset.
"""

from pathlib import Path

import mujoco

WORKSPACE_XML: Path = Path(__file__).parent / "workspace.xml"
assert WORKSPACE_XML.exists(), f"missing workspace model: {WORKSPACE_XML}"

##
# Geometry. The table surface is the plane the arm stands on; the floor
# (mjlab's plane terrain) sits TABLE_HEIGHT below it.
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

# Distractor spawns, kept clear of the target, the box and the arm's swing.
DISTRACTOR_SPAWNS: dict[str, tuple[float, float]] = {
    "green_cube": (0.06, 0.26),
    "blue_cube": (0.13, 0.28),
    "yellow_cube": (0.32, -0.20),
}


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(WORKSPACE_XML))


def get_workspace_cfg():
    """Fixed entity: table, box and the two scene cameras.

    mjlab is imported here for the same reason as in so101_constants: a
    module-level import would make importing the robot modules circular.
    """
    from mjlab.entity import EntityCfg

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, TABLE_HEIGHT)),
        spec_fn=get_spec,
    )


def get_cube_spec(
    rgba: tuple[float, float, float, float],
    size: float = CUBE_SIZE,
    mass: float = CUBE_MASS,
) -> mujoco.MjSpec:
    """Free-floating cube. The body is named ``cube`` so contact selectors can
    address it as ``ContactMatch(mode="body", pattern="cube", entity=...)``."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="cube")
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


def get_cube_cfg(name: str, spawn: tuple[float, float]):
    """Floating cube entity resting on the table at ``spawn``."""
    from mjlab.entity import EntityCfg

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(spawn[0], spawn[1], TABLE_HEIGHT + CUBE_SIZE / 2.0)
        ),
        spec_fn=lambda: get_cube_spec(CUBE_COLORS[name]),
    )
