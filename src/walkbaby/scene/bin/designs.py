"""The geometry of the bin designs.

A bin is a container, so its walls are separate geoms and its middle is empty:
the cube has to fall in. The round bin is a ring of straight segments, which
approximates a circle closely enough for a 30 mm cube.

Every builder takes the plain sizes, so this module knows nothing about the
bin's specification; ``walkbaby.scene.bin`` puts the two together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DESIGNS: tuple[str, ...] = ("open_box", "tapered_box", "round_bin", "low_front")
"""The bin designs.

``open_box`` is a plain square container, ``tapered_box`` leans its walls
outwards so the mouth is wider than the base, ``round_bin`` is circular and
``low_front`` has a low front wall, so a cube can be pushed into it.
"""

ROUND_SEGMENTS = 12
"""How many straight segments the round bin's wall is made of."""

TAPER_ANGLE = 12.0
"""How far the tapered bin's walls lean outwards, in degrees."""


@dataclass(frozen=True)
class BinGeom:
    """One geom of a bin: its shape, its half-size, its position and its turn."""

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


def _floor_geom(
    design: str, inner: float, wall: float, floor_thickness: float
) -> BinGeom:
    """The slab the cube lands on."""
    half = inner / 2.0 + wall
    if design == "round_bin":
        return BinGeom(
            name="floor",
            size=(half, half, floor_thickness / 2.0),
            position=(0.0, 0.0, floor_thickness / 2.0),
            shape="cylinder",
        )
    return BinGeom(
        name="floor",
        size=(half, half, floor_thickness / 2.0),
        position=(0.0, 0.0, floor_thickness / 2.0),
    )


def _tapered_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[BinGeom]:
    """The four walls of a bin whose mouth is wider than its base."""
    half = inner / 2.0
    angle = np.deg2rad(TAPER_ANGLE)
    lean = depth * np.tan(angle)
    wall_z = floor_thickness + depth / 2.0
    half_height = depth / (2.0 * np.cos(angle))
    length = half + lean + wall
    return [
        BinGeom(
            name="wall_px",
            size=(wall / 2.0, length, half_height),
            position=(half + lean / 2.0 + wall / 2.0, 0.0, wall_z),
            quat=_quat_axis(1, angle),
        ),
        BinGeom(
            name="wall_nx",
            size=(wall / 2.0, length, half_height),
            position=(-half - lean / 2.0 - wall / 2.0, 0.0, wall_z),
            quat=_quat_axis(1, -angle),
        ),
        BinGeom(
            name="wall_py",
            size=(length, wall / 2.0, half_height),
            position=(0.0, half + lean / 2.0 + wall / 2.0, wall_z),
            quat=_quat_axis(0, -angle),
        ),
        BinGeom(
            name="wall_ny",
            size=(length, wall / 2.0, half_height),
            position=(0.0, -half - lean / 2.0 - wall / 2.0, wall_z),
            quat=_quat_axis(0, angle),
        ),
    ]


def _square_walls(
    design: str, inner: float, depth: float, wall: float, floor_thickness: float
) -> list[BinGeom]:
    """The four walls of a square bin."""
    half = inner / 2.0
    wall_z = floor_thickness + depth / 2.0
    if design == "tapered_box":
        return _tapered_walls(inner, depth, wall, floor_thickness)
    front_height = depth / 2.0
    if design == "low_front":
        front_height = depth / 4.0
    length = half + wall
    return [
        BinGeom(
            name="wall_px",
            size=(wall / 2.0, length, front_height),
            position=(half + wall / 2.0, 0.0, wall_z),
        ),
        BinGeom(
            name="wall_nx",
            size=(wall / 2.0, length, front_height),
            position=(-half - wall / 2.0, 0.0, wall_z),
        ),
        BinGeom(
            name="wall_py",
            size=(length, wall / 2.0, depth / 2.0),
            position=(0.0, half + wall / 2.0, wall_z),
        ),
        BinGeom(
            name="wall_ny",
            size=(length, wall / 2.0, depth / 2.0),
            position=(0.0, -half - wall / 2.0, wall_z),
        ),
    ]


def _round_walls(inner: float, depth: float, wall: float, floor_thickness: float) -> list[BinGeom]:
    """A ring of straight segments that approximates a circle."""
    radius = inner / 2.0
    wall_z = floor_thickness + depth / 2.0
    centre = radius + wall / 2.0
    segment = 2.0 * centre * np.tan(np.pi / ROUND_SEGMENTS)
    walls = []
    for index in range(ROUND_SEGMENTS):
        angle = 2.0 * np.pi * index / ROUND_SEGMENTS
        walls.append(
            BinGeom(
                name=f"wall_{index:02d}",
                size=(wall / 2.0, segment / 2.0, depth / 2.0),
                position=(centre * np.cos(angle), centre * np.sin(angle), wall_z),
                quat=_quat_axis(2, angle),
            )
        )
    return walls


def geoms(
    design: str,
    inner: float,
    depth: float,
    wall: float,
    floor_thickness: float,
) -> list[BinGeom]:
    """Every geom a design is made of, in the bin's own frame."""
    assert design in DESIGNS, f"unknown bin design {design!r}"
    floor = _floor_geom(design, inner, wall, floor_thickness)
    if design == "round_bin":
        return [floor, *_round_walls(inner, depth, wall, floor_thickness)]
    return [floor, *_square_walls(design, inner, depth, wall, floor_thickness)]


def half_width_at(design: str, inner: float, height: float) -> float:
    """The clear half-width of a bin at ``height`` above its floor.

    A square bin keeps its width, a round one is a circle of that radius and a
    tapered one widens towards its mouth.
    """
    if design == "round_bin":
        return inner / 2.0
    if design == "tapered_box":
        return inner / 2.0 + max(0.0, height) * np.tan(np.deg2rad(TAPER_ANGLE))
    return inner / 2.0
