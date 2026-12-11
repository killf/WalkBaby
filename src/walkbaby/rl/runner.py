"""The training loop: collect, update, log, checkpoint.

Metrics go to ``logs/<experiment>/progress.csv`` and checkpoints to
``model_<iteration>.pt`` in the same directory. Nothing is sent anywhere.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

import numpy as np
import torch

from walkbaby.rl import ppo
from walkbaby.rl.policy import Actor
from walkbaby.rl.policy import Critic
from walkbaby.tasks.pick_cube import PickCubeEnv

EXPERIMENT_NAME = "walkbaby_pick_cube"


@dataclass
class TrainCfg:
    max_iterations: int = 3000
    seed: int = 0
    device: str = "cuda"
    log_dir: Path = Path("logs")
    save_interval: int = 100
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
        """One action, its log-probability and the state value."""
        state = self._to_device(obs["actor"]).unsqueeze(0)
        critic_state = self._to_device(obs["critic"]).unsqueeze(0)
        image = self._to_device(obs["camera"]).unsqueeze(0)
        distribution = self.actor.distribution(state, image)
        action = distribution.sample()
        logprob = distribution.log_prob(action).sum(dim=-1)
        value = self.critic(critic_state, image)
        return action.squeeze(0).cpu().numpy(), logprob.squeeze(), value.squeeze()

    @torch.no_grad()
    def _value(self, obs: dict[str, np.ndarray]) -> torch.Tensor:
        return self.critic(
            self._to_device(obs["critic"]).unsqueeze(0),
            self._to_device(obs["camera"]).unsqueeze(0),
        ).squeeze()

    def collect(self) -> tuple[ppo.RolloutBuffer, dict[str, float]]:
        """One rollout of ``num_steps`` steps, plus the episode statistics."""
        steps = self.cfg.ppo.num_steps
        dims = self.env.state_dims
        buffer = ppo.RolloutBuffer(
            steps,
            dims["actor"],
            dims["critic"],
            self.env.action_dim,
            self.env.image_shape,
        )

        obs = self.env.reset() if self._obs is None else self._obs
        episode_reward = 0.0
        episode_length = 0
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
            done = terminated or truncated

            buffer.actions[step] = torch.as_tensor(action)
            buffer.logprobs[step] = logprob
            buffer.values[step] = value
            buffer.rewards[step] = torch.as_tensor(total)
            buffer.dones[step] = torch.as_tensor(float(done))

            episode_reward += total
            episode_length += 1
            for name, term in rewards.items():
                term_sums[name] = term_sums.get(name, 0.0) + term
            for name, condition in step_causes.items():
                causes[name] = causes.get(name, 0) + int(condition)
            if done:
                finished_rewards.append(episode_reward)
                finished_lengths.append(episode_length)
                episode_reward = 0.0
                episode_length = 0
                # The next episode runs on a newly drawn scene. The draw and
                # the reset are both explicit: a step never resets.
                self.env.randomize_scene()
                obs = self.env.reset()

        self._obs = obs
        # The normalizers are part of the policy, so they learn from the same
        # rollout the update uses.
        self.actor.trunk.normalizer.update(buffer.actor_state)
        self.critic.trunk.normalizer.update(buffer.critic_state)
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
