FROM nvidia/cuda:12.9.1-base-ubuntu24.04

LABEL org.opencontainers.image.title="walkbaby" \
      org.opencontainers.image.description="RL training environments for LeKiwi / SO-ARM on MuJoCo and PyTorch" \
      org.opencontainers.image.source="https://github.com/killf/WalkBaby"

# MUJOCO_GL/MUJOCO_EGL_DEVICE_ID: offscreen rendering on the NVIDIA GPU, never a
# window. NVIDIA_*: which host GPU to expose and which driver libs to mount.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    MUJOCO_EGL_DEVICE_ID=0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# System packages:
#   - python3: the interpreter (3.12 on Ubuntu 24.04, the range pyproject asks
#     for) and python3-venv for the virtualenv it lives in.
#   - libegl1/libgl1: EGL + OpenGL for MuJoCo offscreen render.
#   - libglib2.0-0t64: GLib, needed by the GL/EGL stack on Ubuntu 24.04.
#   - libosmesa6: software-GL fallback (MUJOCO_GL=osmesa) when EGL is absent.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        python3 \
        python3-venv \
        libegl1 \
        libgl1 \
        libglib2.0-0t64 \
        libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Runtime user, created before any content layer so it never invalidates them.
# Only the top directory is handed over: the venv and the sources stay
# root-owned and world-readable, and the user just needs to create logs/ here.
# Ubuntu 24.04 ships a default `ubuntu` user on UID 1000, so it is dropped first.
RUN userdel --remove ubuntu \
    && useradd --create-home --uid 1000 --shell /bin/bash walkbaby \
    && chown walkbaby:walkbaby /app

# The venv is the system Python's own: no second Python is downloaded.
ENV VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:$PATH

# torch and torchvision come from the cu128 index; the rest from PyPI. The
# project itself is installed too, so `python -m walkbaby.train` works from
# anywhere in the image.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python3 -m venv /app/.venv \
    && pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision \
    && pip install ".[cuda,lerobot]"

USER walkbaby
ENV HOME=/home/walkbaby

ENTRYPOINT ["python", "-m", "walkbaby.train"]
CMD ["--help"]
