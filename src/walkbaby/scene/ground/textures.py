"""The ten ground surfaces: photographs of real materials.

Every style is a CC0 photograph of the material it stands for, so the scene
looks like the lab it is meant to imitate instead of like coloured noise. The
files live in ``assets/`` next to this module and ``assets/LICENSE.md`` says
where each one came from and how much of the real world it shows.

Every style is compiled into the model, so the environment can switch between
them in place, without rebuilding the scene.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ASSETS: Path = Path(__file__).parent / "assets"
"""Where the photographs live."""


@dataclass(frozen=True)
class Surface:
    """One ground surface: its photograph, its real size and how it catches the light.

    The photograph carries the colour, ``size`` says how many metres of the
    real material it covers and the material carries the sheen.
    """

    file: str
    size: float
    specular: float
    roughness: float


SURFACES: dict[str, Surface] = {
    "concrete": Surface("concrete.png", size=3.00, specular=0.12, roughness=0.90),
    "wood": Surface("wood.png", size=1.70, specular=0.25, roughness=0.65),
    "tile": Surface("tile.png", size=3.00, specular=0.45, roughness=0.25),
    "marble": Surface("marble.png", size=1.50, specular=0.55, roughness=0.18),
    "carpet": Surface("carpet.png", size=1.70, specular=0.05, roughness=0.95),
    "asphalt": Surface("asphalt.png", size=3.00, specular=0.12, roughness=0.90),
    "grass": Surface("grass.png", size=2.00, specular=0.05, roughness=0.95),
    "steel": Surface("steel.png", size=0.60, specular=0.60, roughness=0.35),
    "rubber": Surface("rubber.png", size=0.75, specular=0.25, roughness=0.60),
    "epoxy": Surface("epoxy.png", size=4.00, specular=0.40, roughness=0.30),
}
"""The ten ground styles, by name. Every ``size`` is the scanned area of the
photograph, so the planks, the tiles and the treads come out life-sized."""

STYLES: tuple[str, ...] = tuple(SURFACES)
"""Every ground style, in a fixed order."""


def path(style: str) -> Path:
    """The file one style's photograph is in."""
    assert style in SURFACES, f"unknown ground style {style!r}"
    return ASSETS / SURFACES[style].file
