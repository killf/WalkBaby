"""Minimal PNG writer, so playing back a policy needs no imaging library."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def write_png(path: Path, image: np.ndarray) -> None:
    """Write an ``(height, width, 3)`` uint8 array as an 8-bit RGB PNG."""
    assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8, (
        f"expected (h, w, 3) uint8, got {image.shape} {image.dtype}"
    )
    height, width = image.shape[:2]
    # Each scanline is prefixed with its filter type, 0 for "none".
    raw = np.concatenate(
        [np.zeros((height, 1), dtype=np.uint8), image.reshape(height, width * 3)], axis=1
    ).tobytes()

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
