"""The ground the whole scene stands on.

The ground is a large finite slab rather than an infinite plane: the scene's
shadows fall on it, the camera sees its edge, and the texture tiles across it.
Ten styles are photographs of real surfaces (see ``textures.py``) and compiled
into the model, so the environment can switch between them in place, without
rebuilding the scene.
"""

from __future__ import annotations

import mujoco

from walkbaby.scene import material
from walkbaby.scene.ground import textures

ENTITY_PREFIX = "ground"
GROUND_GEOM = "floor"

GROUND_HALF_SIZE = 8.0
"""Half-width of the ground, in metres. The whole scene fits inside it with
room to spare, so nothing ever leaves the ground."""

STYLES: tuple[str, ...] = textures.STYLES
"""The ten ground styles. Every one of them is compiled into the model, so a
run can switch between them from one episode to the next."""


def material_name(style: str) -> str:
    """A style's material name."""
    return f"{ENTITY_PREFIX}/ground_{style}"


def texture_name(style: str) -> str:
    """A style's texture name."""
    return f"{ENTITY_PREFIX}/ground_{style}_tex"


def geom_name() -> str:
    """The floor geom's name in the assembled scene."""
    return f"{ENTITY_PREFIX}/{GROUND_GEOM}"


def add_to(spec: mujoco.MjSpec, style: str) -> None:
    """Add the ground to a spec: its textures, its materials and the slab.

    The ground is added to the scene's own spec instead of being attached as a
    separate one, because attaching a spec that carries textures is not
    supported by MuJoCo's ``MjSpec.attach``.
    """
    assert style in STYLES, f"unknown ground style {style!r}"
    for name in STYLES:
        surface = textures.SURFACES[name]
        # Every photograph tiles seamlessly, so it repeats at its own real size.
        repeat = 2.0 * GROUND_HALF_SIZE / surface.size
        spec.add_texture(
            name=texture_name(name),
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(textures.path(name)),
        )
        spec.add_material(
            name=material_name(name),
            textures=[texture_name(name)],
            texrepeat=(repeat, repeat),
            specular=surface.specular,
            roughness=surface.roughness,
        )
    spec.worldbody.add_geom(
        name=geom_name(),
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(GROUND_HALF_SIZE, GROUND_HALF_SIZE, 1.0),
        material=material_name(style),
        # The photograph carries the colour, so the geom must not dim it.
        rgba=(1.0, 1.0, 1.0, 1.0),
    )


def bind_textures(model: mujoco.MjModel) -> None:
    """Point every ground material at its texture in the RGB role."""
    for style in STYLES:
        material.bind_texture(model, material_name(style), texture_name(style))


def set_style(model: mujoco.MjModel, style: str) -> None:
    """Switch the ground to another style's material."""
    assert style in STYLES, f"unknown ground style {style!r}"
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, geom_name()
    )
    style_material = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_MATERIAL, material_name(style)
    )
    assert geom >= 0 and style_material >= 0, "the scene has no ground to restyle"
    model.geom_matid[geom] = style_material


def active_style(model: mujoco.MjModel) -> str:
    """The style the ground is showing right now."""
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, geom_name()
    )
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, int(model.geom_matid[geom]))
    return name.rsplit("/", 1)[-1].removeprefix("ground_")
