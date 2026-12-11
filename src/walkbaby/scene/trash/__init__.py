"""The trash can the cube has to be dropped into.

The trash can is parameterized: the clear width, the depth, the wall thickness
and the colour. The design decides the shape of the walls, the sizes decide how
big it is.

Only the design the scene asks for is compiled into the model, so a scene has
exactly one trash can. Changing the design means building a new scene.

It stands on the floor next to the arm and has a front: the low wall of the
``low_front`` design is on that side. It is never rotated, so it is always
upright and its front always faces the robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from walkbaby.scene import material
from walkbaby.scene.trash import designs
from walkbaby.scene.trash.designs import TrashGeom

ENTITY_PREFIX = "trash"
"""The prefix the trash can's elements carry in the assembled scene."""

BODY_NAME = "trash"
"""The body a design is compiled under."""

ASSETS: Path = Path(__file__).parent / "assets"
"""Where the trash can's photographs live."""

TEXTURE_NAME = "trash_surface_tex"
MATERIAL_NAME = "trash_surface"
"""The surface the trash can is made of: a woven basket wall."""


@dataclass(frozen=True)
class TrashSpec:
    """One trash can: its design, its size and where it stands.

    ``inner`` is the clear width at the base, ``depth`` the height of the walls
    above its floor and ``wall`` their thickness.
    """

    design: str = "open_box"
    position: tuple[float, float] = (0.19, 0.07)
    inner: float = 0.090
    depth: float = 0.035
    wall: float = 0.004
    floor_thickness: float = 0.004
    color: tuple[float, float, float, float] = (0.48, 0.33, 0.19, 1.0)
    """The colour of the woven wall. It stays muted on purpose, so the cube
    stands out against it whatever colour the cube is."""

    @property
    def top(self) -> float:
        """How far the rim reaches above the floor."""
        return self.floor_thickness + self.depth


def prefix(design: str) -> str:
    """The prefix a design's elements carry in the assembled scene."""
    return f"{ENTITY_PREFIX}/{design}/"


def body_name(design: str) -> str:
    """A design's body name in the assembled scene."""
    return f"{prefix(design)}{BODY_NAME}"


def geom_name(design: str, geom: str) -> str:
    """One geom's name in the assembled scene."""
    return f"{prefix(design)}{geom}"


def geoms(spec: TrashSpec) -> list[TrashGeom]:
    """Every geom a design is made of, in the trash can's own frame."""
    return designs.geoms(spec.design, spec.inner, spec.depth, spec.wall, spec.floor_thickness)


def half_width_at(spec: TrashSpec, height: float) -> float:
    """The clear half-width of the trash can at ``height`` above its floor.

    A square one keeps its width, a round one is a circle of that radius and a
    tapered one widens towards its mouth.
    """
    return designs.half_width_at(spec.design, spec.inner, height)


def get_spec(spec: TrashSpec) -> mujoco.MjSpec:
    """The trash can as its own spec, in the design the scene asked for."""
    trash_spec = mujoco.MjSpec()
    body = trash_spec.worldbody.add_body(name=BODY_NAME)
    for geom in geoms(spec):
        body.add_geom(
            name=geom.name,
            type=(
                mujoco.mjtGeom.mjGEOM_CYLINDER
                if geom.shape == "cylinder"
                else mujoco.mjtGeom.mjGEOM_BOX
            ),
            size=geom.size,
            pos=geom.position,
            quat=geom.quat,
            rgba=spec.color,
        )
    return trash_spec


def add_material(spec: mujoco.MjSpec) -> None:
    """The trash can's wall: a photograph of a woven basket and its sheen.

    The photograph is a grey detail map, so its colour stays a scene parameter
    and its hue can still be randomized.
    """
    spec.add_texture(
        name=TEXTURE_NAME,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(ASSETS / "trash_surface.png"),
    )
    spec.add_material(
        name=MATERIAL_NAME,
        textures=[TEXTURE_NAME],
        # The weave is stretched over the wall, so it reads at the trash can's size.
        texrepeat=(0.25, 0.25),
        specular=0.15,
        roughness=0.75,
    )


def bind_material(model: mujoco.MjModel, design: str) -> int:
    """Give every trash can geom the weave, and return the material."""
    surface = material.bind_texture(model, MATERIAL_NAME, TEXTURE_NAME)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name(design))
    assert body >= 0, f"the scene has no {design!r} trash can"
    model.geom_matid[np.nonzero(model.geom_bodyid == body)[0]] = surface
    return surface


def set_geometry(model: mujoco.MjModel, spec: TrashSpec) -> None:
    """Resize and recolour one design's geoms in place.

    MuJoCo takes the colour from the geom, not from the material, so the trash
    can's colour is written here.
    """
    for geom in geoms(spec):
        index = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_name(spec.design, geom.name)
        )
        assert index >= 0, f"the trash can has no geom named {geom.name!r}"
        model.geom_size[index] = geom.size
        model.geom_pos[index] = geom.position
        model.geom_quat[index] = geom.quat
        model.geom_rgba[index] = spec.color


def set_position(model: mujoco.MjModel, spec: TrashSpec) -> None:
    """Put the trash can on the floor at its spot.

    It stands upright: its rotation is written out explicitly, so nothing can
    leave it tilted or upside down, and its front keeps facing the arm.
    """
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name(spec.design))
    assert body >= 0, f"the scene has no {spec.design!r} trash can"
    model.body_pos[body] = (spec.position[0], spec.position[1], 0.0)
    model.body_quat[body] = (1.0, 0.0, 0.0, 0.0)
