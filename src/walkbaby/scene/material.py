"""The one thing every textured surface in the scene needs.

MuJoCo reads a material's diffuse colour from the RGB role of a texture, but
``MjSpec.add_material`` files the texture under the user role. The binding has
to happen after the compile, so every textured surface shares this helper.
"""

from __future__ import annotations

import mujoco

RGB_ROLE = 1
"""The texture slot the renderer reads the diffuse colour from."""


def bind_texture(model: mujoco.MjModel, material: str, texture: str) -> int:
    """Point one material at one texture in the RGB role, and return the material.

    Without this the material renders as a flat colour and the photograph it
    carries never reaches the picture.
    """
    material_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)
    texture_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, texture)
    assert material_id >= 0 and texture_id >= 0, f"the scene has no {material!r}"
    model.mat_texid[material_id][RGB_ROLE] = texture_id
    return material_id
