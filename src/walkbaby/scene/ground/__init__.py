"""The ground the whole scene stands on.

The ground is a large finite slab rather than an infinite plane: the scene's
shadows fall on it, the camera sees its edge, and the texture tiles across it.
Ten styles are generated procedurally (see ``textures.py``) and compiled into
the model, so the environment can switch between them in place, without
rebuilding the scene.
"""

from __future__ import annotations

import mujoco
import numpy as np

from walkbaby.scene.ground import textures

ENTITY_PREFIX = "ground"
GROUND_BODY = "ground"
GROUND_GEOM = "floor"

GROUND_HALF_SIZE = 8.0
"""Half-width of the ground, in metres. The whole scene fits inside it with
room to spare, so nothing ever leaves the ground."""

GROUND_TILE = 1.0
"""How many metres one texture tile covers."""

TEXTURE_SIZE = 128
"""Edge length of one generated texture, in pixels."""

RGB_ROLE = 1
"""The texture slot the renderer reads the diffuse colour from.

``MjSpec.add_material`` files a texture under the user role, but the renderer
only looks at the RGB role, so the materials have to be bound after the
compile.
"""

STYLES: tuple[str, ...] = tuple(textures.GENERATORS)
"""The ten ground styles. Every one of them is compiled into the model, so a
run can switch between them from one episode to the next."""


def material_name(style: str) -> str:
    """A style's material name."""
    return f"ground_{style}"


def texture_name(style: str) -> str:
    """A style's texture name."""
    return f"ground_{style}_tex"


def texture(style: str, size: int = TEXTURE_SIZE) -> np.ndarray:
    """One tile of a style's texture, ``(size, size, 3)`` in [0, 255]."""
    return (textures.generate(style, size) * 255.0).astype(np.uint8)


def add_to(spec: mujoco.MjSpec, style: str, half_size: float = GROUND_HALF_SIZE) -> None:
    """Add the ground to a spec: its textures, its materials and the slab.

    The ground is added to the scene's own spec instead of being attached as a
    separate one, because attaching a spec that carries textures is not
    supported by MuJoCo's ``MjSpec.attach``.
    """
    assert style in STYLES, f"unknown ground style {style!r}"
    repeat = 2.0 * half_size / GROUND_TILE
    for name in STYLES:
        pixels = texture(name)
        spec.add_texture(
            name=f"{ENTITY_PREFIX}/{texture_name(name)}",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=TEXTURE_SIZE,
            height=TEXTURE_SIZE,
            data=pixels.reshape(-1).tolist(),
        )
        spec.add_material(
            name=f"{ENTITY_PREFIX}/{material_name(name)}",
            textures=[f"{ENTITY_PREFIX}/{texture_name(name)}"],
            texrepeat=(repeat, repeat),
        )
    spec.worldbody.add_geom(
        name=f"{ENTITY_PREFIX}/{GROUND_GEOM}",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(half_size, half_size, 1.0),
        material=f"{ENTITY_PREFIX}/{material_name(style)}",
    )


def bind_textures(model: mujoco.MjModel) -> None:
    """Point every ground material at its texture in the RGB role."""
    for style in STYLES:
        material = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{ENTITY_PREFIX}/{material_name(style)}"
        )
        texture = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_TEXTURE, f"{ENTITY_PREFIX}/{texture_name(style)}"
        )
        if material >= 0 and texture >= 0:
            model.mat_texid[material][RGB_ROLE] = texture


def set_style(model: mujoco.MjModel, style: str) -> None:
    """Switch the ground to another style's material."""
    assert style in STYLES, f"unknown ground style {style!r}"
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{ENTITY_PREFIX}/{GROUND_GEOM}"
    )
    material = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{ENTITY_PREFIX}/{material_name(style)}"
    )
    assert geom >= 0 and material >= 0, "the scene has no ground to restyle"
    model.geom_matid[geom] = material
