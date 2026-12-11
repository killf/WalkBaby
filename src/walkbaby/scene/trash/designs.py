"""The geometry of the trash can designs.

A trash can is a container, so its walls are separate geoms and its middle
is empty: the cube has to fall in. The round one is a ring of straight segments, which
approximates a circle closely enough for a 30 mm cube.

Every builder takes the plain sizes, so this module knows nothing about the
trash can's specification; ``walkbaby.scene.trash`` puts the two together.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

DESIGNS: tuple[str, ...] = ("open_box", "tapered_box", "round_trash", "low_front")
"""The trash can designs.

``open_box`` is a plain square container, ``tapered_box`` leans its walls
outwards so the mouth is wider than the base, ``round_trash`` is circular and
``low_front`` has a low front wall, so a cube can be pushed into it.
"""

ROUND_SEGMENTS = 12
"""How many straight segments the round trash can's wall is made of."""

TAPER_ANGLE = 12.0
"""How far the tapered trash can's walls lean outwards, in degrees."""

RIM_THICKNESS = 0.004
"""How thick the lip on top of the walls is."""

RIM_OVERHANG = 0.002
"""How far the lip sticks out over the wall."""


@dataclass(frozen=True)
class TrashGeom:
    """One geom of a trash can: its shape, its half-size, its position and its turn."""

    name: str
    size: tuple[float, float, float]
    position: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    shape: str = "box"


def _quat_axis(axis: int, angle: float) -> tuple[float, float, float, float]:
    """A quaternion rotating by ``angle`` radians about axis 0, 1 or 2."""
    half = angle / 2.0
    quaternion = np.zeros(4)
    quaternion[0] = np.cos(half)
    quaternion[axis + 1] = np.sin(half)
    return tuple(float(value) for value in quaternion)


def _rim(wall: TrashGeom) -> TrashGeom:
    """The lip that sits on top of a wall.

    It is the wall's own shape, a little thicker and a little wider, so the
    trash can gets the rim every basket has.
    """
    size = list(wall.size)
    size[int(np.argmin(size))] += RIM_OVERHANG
    size[2] = RIM_THICKNESS / 2.0
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array(wall.quat))
    offset = rotation.reshape(3, 3) @ np.array([0.0, 0.0, wall.size[2] + RIM_THICKNESS / 2.0])
    return TrashGeom(
        name=f"{wall.name}_rim",
        size=tuple(size),
        position=tuple(float(wall.position[i] + offset[i]) for i in range(3)),
        quat=wall.quat,
        shape=wall.shape,
    )


def _square_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[TrashGeom]:
    """The four walls of a square trash can."""
    half = inner / 2.0
    wall_z = floor_thickness + depth / 2.0
    length = half + wall
    return [
        TrashGeom("wall_px", (wall / 2.0, length, depth / 2.0), (half + wall / 2.0, 0.0, wall_z)),
        TrashGeom("wall_nx", (wall / 2.0, length, depth / 2.0), (-half - wall / 2.0, 0.0, wall_z)),
        TrashGeom("wall_py", (length, wall / 2.0, depth / 2.0), (0.0, half + wall / 2.0, wall_z)),
        TrashGeom("wall_ny", (length, wall / 2.0, depth / 2.0), (0.0, -half - wall / 2.0, wall_z)),
    ]


def _low_front_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[TrashGeom]:
    """The four walls of a trash can whose front wall is low.

    The front is the negative x side: that is the side the robot comes from.
    """
    walls = _square_walls(inner, depth, wall, floor_thickness)
    front = walls[1]
    return [
        *walls[:1],
        TrashGeom(
            front.name,
            (front.size[0], front.size[1], depth / 4.0),
            front.position,
        ),
        *walls[2:],
    ]


def _tapered_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[TrashGeom]:
    """The four walls of a trash can whose mouth is wider than its base."""
    half = inner / 2.0
    angle = np.deg2rad(TAPER_ANGLE)
    lean = depth * np.tan(angle)
    wall_z = floor_thickness + depth / 2.0
    half_height = depth / (2.0 * np.cos(angle))
    length = half + lean + wall
    return [
        TrashGeom(
            "wall_px",
            (wall / 2.0, length, half_height),
            (half + lean / 2.0 + wall / 2.0, 0.0, wall_z),
            _quat_axis(1, angle),
        ),
        TrashGeom(
            "wall_nx",
            (wall / 2.0, length, half_height),
            (-half - lean / 2.0 - wall / 2.0, 0.0, wall_z),
            _quat_axis(1, -angle),
        ),
        TrashGeom(
            "wall_py",
            (length, wall / 2.0, half_height),
            (0.0, half + lean / 2.0 + wall / 2.0, wall_z),
            _quat_axis(0, -angle),
        ),
        TrashGeom(
            "wall_ny",
            (length, wall / 2.0, half_height),
            (0.0, -half - lean / 2.0 - wall / 2.0, wall_z),
            _quat_axis(0, angle),
        ),
    ]


def _round_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[TrashGeom]:
    """A ring of straight segments that approximates a circle."""
    radius = inner / 2.0
    wall_z = floor_thickness + depth / 2.0
    centre = radius + wall / 2.0
    segment = 2.0 * centre * np.tan(np.pi / ROUND_SEGMENTS)
    walls = []
    for index in range(ROUND_SEGMENTS):
        angle = 2.0 * np.pi * index / ROUND_SEGMENTS
        walls.append(
            TrashGeom(
                f"wall_{index:02d}",
                (wall / 2.0, segment / 2.0, depth / 2.0),
                (centre * np.cos(angle), centre * np.sin(angle), wall_z),
                _quat_axis(2, angle),
            )
        )
    return walls


def geoms(
    design: str,
    inner: float,
    depth: float,
    wall: float,
    floor_thickness: float,
) -> list[TrashGeom]:
    """Every geom a design is made of, in the trash can's own frame."""
    assert design in DESIGNS, f"unknown trash can design {design!r}"
    half = inner / 2.0 + wall
    floor = TrashGeom(
        "floor",
        (half, half, floor_thickness / 2.0),
        (0.0, 0.0, floor_thickness / 2.0),
        shape="cylinder" if design == "round_trash" else "box",
    )
    if design == "round_trash":
        walls = _round_walls(inner, depth, wall, floor_thickness)
    elif design == "tapered_box":
        walls = _tapered_walls(inner, depth, wall, floor_thickness)
    elif design == "low_front":
        walls = _low_front_walls(inner, depth, wall, floor_thickness)
    else:
        walls = _square_walls(inner, depth, wall, floor_thickness)
    return [floor, *walls, *(_rim(wall) for wall in walls)]


def half_width_at(design: str, inner: float, height: float) -> float:
    """The clear half-width of a trash can at ``height`` above its floor.

    A square trash can keeps its width, a round one is a circle of that
    radius and a tapered one widens towards its mouth.
    """
    if design == "round_trash":
        return inner / 2.0
    if design == "tapered_box":
        return inner / 2.0 + max(0.0, height) * np.tan(np.deg2rad(TAPER_ANGLE))
    return inner / 2.0
