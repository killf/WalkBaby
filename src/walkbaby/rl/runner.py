"""The training loop: collect, update, log, checkpoint.

Metrics go to ``logs/<experiment>/progress.csv`` and checkpoints to
``model_<iteration>.pt`` in the same directory. Nothing is sent anywhere.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from walkbaby.rl import ppo
from walkbaby.rl.policy import Actor, Critic
from walkbaby.tasks.pick_cube import PickCubeEnv

EXPERIMENT_NAME = "walkbaby_pick_cube"


@dataclass
class TrainCfg:
    num_envs: int = 256
    max_iterations: int = 3000
    seed: int = 0
    device: str = "cuda"
    log_dir: Path = Path("logs")
    save_interval: int = 100
    num_threads: int = 0
    ppo: ppo.PpoCfg = field(default_factory=ppo.PpoCfg)


class Runner:
    """Owns the environment, the networks and the optimizer."""

    def __init__(self, env: PickCubeEnv, cfg: TrainCfg):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)

        dims = env.state_dims
        self.actor = Actor(dims["actor"], env.image_shape, env.action_dim).to(self.device)
        self.critic = Critic(dims["critic"], env.image_shape).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=cfg.ppo.learning_rate,
        )
        self.iteration = 0
        self.run_dir = cfg.log_dir / EXPERIMENT_NAME
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._obs: dict[str, np.ndarray] | None = None

    ##
    # Interaction.
    ##

    def _to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=self.device)

    @torch.no_grad()
    def _act(self, obs: dict[str, np.ndarray]) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        state = self._to_device(obs["actor"])
        critic_state = self._to_device(obs["critic"])
        image = self._to_device(obs["camera"])
        distribution = self.actor.distribution(state, image)
        action = distribution.sample()
        logprob = distribution.log_prob(action).sum(dim=-1)
        value = self.critic(critic_state, image)
        return action.cpu().numpy(), logprob.cpu(), value.cpu()

    @torch.no_grad()
    def _value(self, obs: dict[str, np.ndarray]) -> torch.Tensor:
        return self.critic(
            self._to_device(obs["critic"]), self._to_device(obs["camera"])
        ).cpu()

    def collect(self) -> tuple[ppo.RolloutBuffer, dict[str, float]]:
        """One rollout of ``num_steps_per_env`` steps, plus the episode statistics."""
        steps = self.cfg.ppo.num_steps_per_env
        dims = self.env.state_dims
        buffer = ppo.RolloutBuffer(
            steps,
            self.env.num_envs,
            dims["actor"],
            dims["critic"],
            self.env.action_dim,
            self.env.image_shape,
        )

        obs = self.env.reset() if self._obs is None else self._obs
        episode_reward = np.zeros(self.env.num_envs)
        episode_length = np.zeros(self.env.num_envs)
        finished_rewards: list[float] = []
        finished_lengths: list[float] = []
        term_sums: dict[str, float] = {}
        causes: dict[str, int] = {}

        for step in range(steps):
            # The buffer keeps the observation the action was computed from.
            buffer.actor_state[step] = torch.as_tensor(obs["actor"])
            buffer.critic_state[step] = torch.as_tensor(obs["critic"])
            buffer.image[step] = torch.as_tensor(obs["camera"])

            action, logprob, value = self._act(obs)
            obs, rewards, terminated, truncated, step_causes = self.env.step(action)
            total = sum(rewards.values())
            done = terminated | truncated

            buffer.actions[step] = torch.as_tensor(action)
            buffer.logprobs[step] = logprob
            buffer.values[step] = value
            buffer.rewards[step] = torch.as_tensor(total)
            buffer.dones[step] = torch.as_tensor(done.astype(np.float32))

            episode_reward += total
            episode_length += 1
            for name, values in rewards.items():
                term_sums[name] = term_sums.get(name, 0.0) + float(values.mean())
            for name, condition in step_causes.items():
                causes[name] = causes.get(name, 0) + int(condition.sum())
            if done.any():
                finished_rewards.extend(episode_reward[done].tolist())
                finished_lengths.extend(episode_length[done].tolist())
                episode_reward[done] = 0.0
                episode_length[done] = 0.0

        self._obs = obs
        # The normalizers are part of the policy, so they learn from the same
        # rollout the update uses.
        self.actor.trunk.normalizer.update(buffer.actor_state.reshape(-1, buffer.actor_state.shape[-1]))
        self.critic.trunk.normalizer.update(buffer.critic_state.reshape(-1, buffer.critic_state.shape[-1]))
        buffer.compute_returns(self._value(obs), self.cfg.ppo.gamma, self.cfg.ppo.lam)

        stats = {f"reward/{name}": total / steps for name, total in term_sums.items()}
        stats.update({f"terminated/{name}": float(count) for name, count in causes.items()})
        stats["mean_reward"] = (
            float(np.mean(finished_rewards)) if finished_rewards else float("nan")
        )
        stats["mean_episode_length"] = (
            float(np.mean(finished_lengths)) if finished_lengths else float("nan")
        )
        stats["episodes"] = float(len(finished_rewards))
        return buffer, stats

    ##
    # Loop.
    ##

    def train(self) -> None:
        for iteration in range(self.iteration, self.cfg.max_iterations):
            self.iteration = iteration
            self.env.set_iteration(iteration)

            started = time.perf_counter()
            buffer, stats = self.collect()
            collect_time = time.perf_counter() - started

            started = time.perf_counter()
            metrics = ppo.update(
                self.actor, self.critic, self.optimizer, buffer, self.cfg.ppo, self.device
            )
            update_time = time.perf_counter() - started

            row = {
                "iteration": iteration,
                **stats,
                **{f"ppo/{name}": value for name, value in metrics.items()},
                "time/collect_s": collect_time,
                "time/update_s": update_time,
            }
            self._log(row)
            if (iteration + 1) % self.cfg.save_interval == 0:
                self.save(self.run_dir / f"model_{iteration + 1}.pt")

    def _log(self, row: dict[str, float]) -> None:
        path = self.run_dir / "progress.csv"
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        causes = {
            name.removeprefix("terminated/"): int(count)
            for name, count in row.items()
            if name.startswith("terminated/") and count
        }
        print(
            f"iter {row['iteration']:5d} | reward {row['mean_reward']:9.3f} | "
            f"length {row['mean_episode_length']:7.1f} | "
            f"kl {row['ppo/kl']:.4f} | lr {row['ppo/learning_rate']:.2e} | "
            f"{row['time/collect_s']:.1f}+{row['time/update_s']:.1f} s | "
            f"ended {causes}",
            flush=True,
        )

    ##
    # Checkpoints.
    ##

    def save(self, path: Path) -> None:
        torch.save(
            {
                "iteration": self.iteration,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: Path, resume: bool) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        if resume:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.iteration = int(checkpoint["iteration"]) + 1
