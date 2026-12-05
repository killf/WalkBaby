# syntax=docker/dockerfile:1.7
#
# WalkBaby training image: mjlab (MuJoCo Warp) + PPO on a single NVIDIA GPU.
#
# Build (from the repo root):
#   docker build -t walkbaby:latest .
#
# Run training on the host (single A10 or any CUDA GPU):
#   docker run --rm --gpus '"device=0"' \
#     -e WANDB_API_KEY -e WANDB_ENTITY -e WANDB_PROJECT \
#     -v "$PWD/logs:/app/logs" -v "$PWD/output:/app/output" \
#     walkbaby:latest train WalkBaby-PickCube-ArmOnly \
#       --env.scene.num-envs 4096 --agent.max_iterations 20000
#
# Host requirements:
#   - NVIDIA driver >= 525 (CUDA 12.x); 570+ recommended.
#   - nvidia-container-toolkit so `--gpus all` can see the card.
#   - The CUDA runtime ships in the pip wheels (torch cu128, warp cu12), not in
#     the base image; the host driver provides the kernel side.

FROM nvidia/cuda:12.9.1-base-ubuntu24.04 AS base

LABEL org.opencontainers.image.title="walkbaby" \
      org.opencontainers.image.description="RL training environments for LeKiwi / SO-ARM on mjlab" \
      org.opencontainers.image.source="https://github.com/killf/WalkBaby"

# MUJOCO_GL/MUJOCO_EGL_DEVICE_ID: offscreen rendering on the NVIDIA GPU, never a
# window. NVIDIA_*: which host GPU to expose and which driver libs to mount.
# UV_*: managed CPython in a world-readable location (the runtime user is
# unprivileged), project venv inside the image, copy instead of hardlink, and a
# cache directory the runtime user owns.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID=0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    UV_PYTHON=3.12 \
    UV_PYTHON_DOWNLOADS=automatic \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_CACHE_DIR=/home/walkbaby/.cache/uv

# System packages:
#   - libegl1/libgl1: EGL + OpenGL for MuJoCo offscreen render.
#   - libglib2.0-0t64: GLib, needed by the GL/EGL stack on Ubuntu 24.04.
#   - libosmesa6: software-GL fallback (MUJOCO_GL=osmesa) when EGL is absent.
#   - git/curl: wandb git metadata and health checks.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libegl1 \
        libgl1 \
        libglib2.0-0t64 \
        libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

# uv drives the environment: dependency resolution, venv, and `uv run`.
COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

WORKDIR /app

# Runtime user, created before any content layer so it never invalidates them.
# Only the top directory is handed over: the venv and the sources stay
# root-owned and world-readable, and the user just needs to create logs/ here.
# Ubuntu 24.04 ships a default `ubuntu` user on UID 1000, so it is dropped first.
RUN userdel --remove ubuntu \
    && useradd --create-home --uid 1000 --shell /bin/bash walkbaby \
    && chown walkbaby:walkbaby /app

# Dependency layer: resolved from the committed uv.lock, cached separately from
# the source so code changes do not re-download the CUDA wheels.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/home/walkbaby/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Application layer.
COPY src/ ./src/
COPY README.md LICENSE ./
RUN --mount=type=cache,target=/home/walkbaby/.cache/uv \
    uv sync --frozen --no-dev

USER walkbaby
ENV HOME=/home/walkbaby

# `uv run --frozen --no-sync` uses the venv baked into the image and never
# touches the network or the lockfile at run time.
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync"]
CMD ["list-envs"]
