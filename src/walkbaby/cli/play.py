"""Playback entry point: ``play <TASK_ID> --checkpoint model_XXXX.pt``.

Runs the trained policy deterministically and writes the wrist camera's frames
as PNGs, one per policy step, so a run can be checked by eye. Sim metrics can
pass while the picture fails; the frames are the ground truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from walkbaby.rl.policy import Actor
from walkbaby.tasks import make_env, task_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a trained WalkBaby policy.")
    parser.add_argument("task", choices=task_ids())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("logs/play"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    env = make_env(
        args.task,
        num_envs=args.num_envs,
        seed=args.seed,
        num_threads=args.num_threads,
        play=True,
    )
    actor = Actor(env.state_dims["actor"], env.image_shape, env.action_dim).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    obs = env.reset()
    returns = np.zeros(args.num_envs)
    try:
        for step in range(args.steps):
            with torch.no_grad():
                action = actor(
                    torch.as_tensor(obs["actor"], device=device),
                    torch.as_tensor(obs["camera"], device=device),
                )
            obs, rewards, terminated, truncated, _ = env.step(action.cpu().numpy())
            returns += sum(rewards.values())
            for index in range(args.num_envs):
                frame = args.out / f"env{index}" / f"{step:05d}.png"
                frame.parent.mkdir(parents=True, exist_ok=True)
                # MuJoCo renders RGB, OpenCV writes BGR.
                cv2.imwrite(str(frame), cv2.cvtColor(obs["camera"][index], cv2.COLOR_RGB2BGR))
            print(
                f"step {step:4d} | reward {sum(rewards.values()).mean():+8.3f} | "
                f"return {returns.mean():+9.3f} | done {int((terminated | truncated).sum())}",
                flush=True,
            )
    finally:
        env.close()
    print(f"frames in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
