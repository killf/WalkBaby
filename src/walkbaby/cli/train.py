"""Training entry point: ``train <TASK_ID>``."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from walkbaby.rl.export import export_actor
from walkbaby.rl.runner import Runner, TrainCfg
from walkbaby.tasks import make_env, task_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a WalkBaby task with PPO.")
    parser.add_argument("task", choices=task_ids())
    parser.add_argument("--max-iterations", type=int, default=3000)
    parser.add_argument("--num-steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--export-onnx",
        type=Path,
        default=None,
        help="write the trained actor to this ONNX file after training",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainCfg(
        max_iterations=args.max_iterations,
        seed=args.seed,
        device=args.device,
        log_dir=args.log_dir,
        save_interval=args.save_interval,
    )
    cfg.ppo.num_steps = args.num_steps

    env = make_env(args.task, seed=cfg.seed)
    runner = Runner(env, cfg)
    if args.checkpoint is not None:
        runner.load(args.checkpoint, resume=args.resume)

    try:
        runner.train()
        if args.export_onnx is not None:
            export_actor(
                runner.actor, env.state_dims["actor"], env.image_shape, args.export_onnx
            )
            print(f"wrote {args.export_onnx}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
