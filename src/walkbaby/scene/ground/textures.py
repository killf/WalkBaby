"""The ten ground textures, generated from noise.

Every generator returns one seamless tile: the noise is built from a small
random grid that is repeated and smoothed, so the tile wraps without a seam.
The seed is fixed per style, so a run always builds the same ground.
"""

from __future__ import annotations

import zlib

import numpy as np


def _blocks(rng: np.random.Generator, size: int, cells: int, channels: int = 1) -> np.ndarray:
    """Smooth noise that tiles, ``(size, size)`` or ``(size, size, channels)``."""
    grid = rng.random((cells, cells, channels))
    block = max(1, size // cells)
    image = np.repeat(np.repeat(grid, block, axis=0), block, axis=1)
    repeats = int(np.ceil(size / image.shape[0]))
    image = np.tile(image, (repeats, repeats, 1))[:size, :size]
    for _ in range(3):
        image = (image + np.roll(image, 1, axis=0) + np.roll(image, 1, axis=1)) / 3.0
    return image[:, :, 0] if channels == 1 else image


def _grey(value: np.ndarray) -> np.ndarray:
    """A single channel of values as an RGB image."""
    if value.ndim == 2:
        value = value[:, :, None]
    return np.repeat(value[:, :, :1], 3, axis=2)


def concrete(rng: np.random.Generator, size: int) -> np.ndarray:
    """Grey concrete with broad blotches and a fine aggregate speckle."""
    value = 0.58 + 0.10 * _blocks(rng, size, 8) + 0.05 * _blocks(rng, size, 48)
    return _grey(np.clip(value, 0.0, 1.0))


def wood(rng: np.random.Generator, size: int) -> np.ndarray:
    """Oak planks: a board pattern with grain along each board."""
    boards = 8
    height = size // boards
    tone = rng.random(boards)
    phase = rng.random(boards) * 2.0 * np.pi
    frequency = rng.integers(6, 14, size=boards)
    grain = np.zeros((size, size))
    for board in range(boards):
        rows = slice(board * height, (board + 1) * height)
        line = np.sin(
            2.0 * np.pi * frequency[board] * np.arange(size)[None, :] / size + phase[board]
        )
        grain[rows] = line
    board_index = np.arange(size) // height
    value = (
        0.55
        + 0.35 * tone[board_index][:, None]
        + 0.10 * grain
        + 0.05 * _blocks(rng, size, 64)
    )
    seam = np.zeros((size, 1))
    for board in range(boards):
        seam[board * height : board * height + 2] = 1.0
    value = value - 0.20 * seam
    # A warm oak: more red than green, and a good deal less blue.
    rgb = np.dstack([value * 0.62, value * 0.40, value * 0.22])
    return np.clip(rgb, 0.0, 1.0)


def tile(rng: np.random.Generator, size: int) -> np.ndarray:
    """Ceramic tiles with grout lines between them."""
    tiles = 4
    pitch = size // tiles
    shade = rng.random((tiles, tiles))
    value = np.zeros((size, size))
    for row in range(tiles):
        for column in range(tiles):
            value[row * pitch : (row + 1) * pitch, column * pitch : (column + 1) * pitch] = (
                0.72 + 0.06 * shade[row, column]
            )
    grout = np.zeros((size, size), dtype=bool)
    for index in range(0, size, pitch):
        grout[index : index + 2, :] = True
        grout[:, index : index + 2] = True
    value = np.where(grout, 0.42, value)
    value = value + 0.02 * _blocks(rng, size, 64)
    return _grey(np.clip(value, 0.0, 1.0))


def marble(rng: np.random.Generator, size: int) -> np.ndarray:
    """White marble with grey veins."""
    value = np.full((size, size), 0.88)
    for _ in range(6):
        frequency = rng.integers(1, 4)
        phase = rng.random() * 2.0 * np.pi
        angle = rng.random() * 2.0 * np.pi
        x = np.arange(size)[:, None] * np.cos(angle) + np.arange(size)[None, :] * np.sin(angle)
        vein = np.sin(2.0 * np.pi * frequency * x / size + phase)
        value = value - 0.16 * np.clip(1.0 - np.abs(vein) * 3.0, 0.0, 1.0)
    value = value + 0.02 * _blocks(rng, size, 32)
    return _grey(np.clip(value, 0.0, 1.0))


def carpet(rng: np.random.Generator, size: int) -> np.ndarray:
    """Dense carpet: warm, dark and woven."""
    weave = np.indices((size, size)).sum(axis=0) % 2
    value = 0.28 + 0.05 * _blocks(rng, size, 16) + 0.04 * _blocks(rng, size, 64)
    value = value + 0.02 * weave
    # A warm brown-grey, the colour of a carpet in a lab.
    rgb = np.dstack([value * 1.10, value * 0.92, value * 0.78])
    return np.clip(rgb, 0.0, 1.0)


def asphalt(rng: np.random.Generator, size: int) -> np.ndarray:
    """Dark asphalt with a coarse speckle."""
    value = 0.16 + 0.10 * _blocks(rng, size, 32) + 0.07 * _blocks(rng, size, 96)
    return _grey(np.clip(value, 0.0, 1.0))


def grass(rng: np.random.Generator, size: int) -> np.ndarray:
    """Grass: green with clumpy blades and a few dry patches."""
    value = 0.20 + 0.16 * _blocks(rng, size, 12) + 0.10 * _blocks(rng, size, 48)
    dry = _blocks(rng, size, 6, channels=3)
    rgb = np.dstack([
        value * 0.55 + dry[:, :, 0] * 0.20,
        value * 1.30 + dry[:, :, 1] * 0.10,
        value * 0.45,
    ])
    return np.clip(rgb, 0.0, 1.0)


def steel(rng: np.random.Generator, size: int) -> np.ndarray:
    """Brushed steel: fine streaks along one axis."""
    rows = rng.random((size, 1))
    value = 0.62 + 0.10 * rows + 0.03 * _blocks(rng, size, 16)
    return _grey(np.clip(value, 0.0, 1.0))


def rubber(rng: np.random.Generator, size: int) -> np.ndarray:
    """Dark rubber mat with a dotted tread."""
    value = 0.13 + 0.03 * _blocks(rng, size, 32)
    rows = np.arange(size)[:, None]
    columns = np.arange(size)[None, :]
    dots = ((rows % 16) - 8) ** 2 + ((columns % 16) - 8) ** 2 < 9
    value = np.where(dots, value + 0.05, value)
    return _grey(np.clip(value, 0.0, 1.0))


def epoxy(rng: np.random.Generator, size: int) -> np.ndarray:
    """Lab floor: pale grey-blue with coloured chips in it."""
    value = 0.66 + 0.04 * _blocks(rng, size, 16)
    rgb = np.dstack([value * 0.96, value * 0.99, value * 1.02])
    chips = rng.random((size, size)) < 0.02
    colours = rng.random((size, size, 3))
    rgb = np.where(chips[:, :, None], colours, rgb)
    return np.clip(rgb, 0.0, 1.0)


GENERATORS = {
    "concrete": concrete,
    "wood": wood,
    "tile": tile,
    "marble": marble,
    "carpet": carpet,
    "asphalt": asphalt,
    "grass": grass,
    "steel": steel,
    "rubber": rubber,
    "epoxy": epoxy,
}
"""One generator per style, by style name."""


def generate(style: str, size: int) -> np.ndarray:
    """One tile of a style's texture, ``(size, size, 3)`` in [0, 1]."""
    assert style in GENERATORS, f"unknown ground style {style!r}"
    seed = zlib.crc32(style.encode())
    return GENERATORS[style](np.random.default_rng(seed), size)
