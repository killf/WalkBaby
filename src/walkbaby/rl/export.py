"""Export a trained actor to ONNX.

The exported graph contains the observation normalizer and the ``/255`` image
scaling, so the deployment side feeds raw observations: a state vector in the
environment's units and an image in ``[0, 255]``. A hand-converted checkpoint
that leaves the normalizer out looks fine in simulation and fails on hardware.
"""

from __future__ import annotations

from pathlib import Path

import torch

from walkbaby.rl.policy import Actor


def export_actor(
    actor: Actor,
    state_dim: int,
    image_shape: tuple[int, int, int],
    path: Path,
) -> Path:
    """Write ``actor`` to ``path`` as an ONNX graph with a dynamic batch axis."""
    try:
        import onnx  # noqa: F401
    except ModuleNotFoundError as error:  # pragma: no cover - depends on the extra
        raise ModuleNotFoundError(
            "ONNX export needs the optional 'export' extra: "
            "uv sync --extra <cuda|rocm> --extra export"
        ) from error

    path.parent.mkdir(parents=True, exist_ok=True)
    actor = actor.eval().cpu()
    state = torch.zeros(1, state_dim)
    image = torch.zeros(1, *image_shape)
    torch.onnx.export(
        actor,
        (state, image),
        path,
        input_names=["state", "image"],
        output_names=["action"],
        dynamic_axes={
            "state": {0: "batch"},
            "image": {0: "batch"},
            "action": {0: "batch"},
        },
        dynamo=False,
    )
    return path
