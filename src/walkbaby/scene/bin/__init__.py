"""The bin the cube has to be dropped into.

Several designs are available and every one of them is parameterized: the
clear width, the depth, the wall thickness and the colour. The design decides
the shape of the walls, the sizes decide how big the bin is.

Every design is compiled into the model as a body of its own, so the
environment can switch between them in place, without rebuilding the scene.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

from walkbaby.scene.bin import designs
from walkbaby.scene.bin.designs import DESIGNS, ROUND_SEGMENTS, TAPER_ANGLE, BinGeom

ENTITY_PREFIX = "bin"
"""The prefix the bins' elements carry in the assembled scene."""

__all__ = [
    "DESIGNS",
    "ROUND_SEGMENTS",
    "TAPER_ANGLE",
    "BinGeom",
    "BinSpec",
    "body_name",
    "designs",
    "geoms",
    "get_specs",
    "half_width_at",
    "set_active",
    "set_geometry",
]


@dataclass(frozen=True)
class BinSpec:
    """One bin: its design, its size and where it stands.

    ``inner`` is the clear width at the base, ``depth`` the height of the walls
    above the bin floor and ``wall`` their thickness.
    """

    design: str = "open_box"
    position: tuple[float, float] = (0.19, 0.07)
    inner: float = 0.090
    depth: float = 0.035
    wall: float = 0.004
    floor_thickness: float = 0.004
    color: tuple[float, float, float, float] = (0.22, 0.60, 0.33, 1.0)

    @property
    def top(self) -> float:
        """How far the rim reaches above the table."""
        return self.floor_thickness + self.depth


def body_name(design: str) -> str:
    """The body a design is compiled under, inside its own spec."""
    return "bin"


def prefix(design: str) -> str:
    """The prefix a design's elements carry in the assembled scene."""
    return f"{ENTITY_PREFIX}/{design}/"


def geoms(spec: BinSpec) -> list[BinGeom]:
    """Every geom a design is made of, in the bin's own frame."""
    return designs.geoms(
        spec.design, spec.inner, spec.depth, spec.wall, spec.floor_thickness
    )


def half_width_at(spec: BinSpec, height: float) -> float:
    """The clear half-width of the bin at ``height`` above its floor."""
    return designs.half_width_at(spec.design, spec.inner, height)


def get_specs(spec: BinSpec) -> list[tuple[str, mujoco.MjSpec]]:
    """Every design as its own spec, so the environment can switch between them."""
    specs = []
    for design in DESIGNS:
        design_spec = mujoco.MjSpec()
        body = design_spec.worldbody.add_body(name=body_name(design))
        for geom in geoms(replace_design(spec, design)):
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
        specs.append((design, design_spec))
    return specs


def replace_design(spec: BinSpec, design: str) -> BinSpec:
    """The same bin in another design."""
    return BinSpec(
        design=design,
        position=spec.position,
        inner=spec.inner,
        depth=spec.depth,
        wall=spec.wall,
        floor_thickness=spec.floor_thickness,
        color=spec.color,
    )


def set_geometry(model: mujoco.MjModel, spec: BinSpec) -> None:
    """Resize and recolour one design's geoms in place."""
    for geom in geoms(spec):
        index = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, _geom_name(spec.design, geom.name)
        )
        assert index >= 0, f"the bin has no geom named {geom.name!r}"
        model.geom_size[index] = geom.size
        model.geom_pos[index] = geom.position
        model.geom_quat[index] = geom.quat
        model.geom_rgba[index] = spec.color


def set_active(model: mujoco.MjModel, spec: BinSpec, height: float) -> None:
    """Bring one design into the scene and move the others out of the way."""
    for design in DESIGNS:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _body_name(design))
        assert body >= 0, f"the scene has no {design!r} bin"
        if design == spec.design:
            model.body_pos[body] = (spec.position[0], spec.position[1], height)
        else:
            model.body_pos[body] = (0.0, 0.0, -100.0)


def _body_name(design: str) -> str:
    """A design's body name in the assembled scene."""
    return f"{prefix(design)}{body_name(design)}"


def _geom_name(design: str, geom: str) -> str:
    """One geom's name in the assembled scene."""
    return f"{prefix(design)}{geom}"
