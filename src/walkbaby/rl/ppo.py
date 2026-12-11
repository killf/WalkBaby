"""PPO: the rollout buffer, the advantage estimate and the update.

The buffer lives on the CPU and each minibatch is moved to the accelerator, so
the memory cost does not scale with the GPU and only the images are actually
transferred.

One environment means the rollout's batch axis is time: a rollout of ``num_steps``
steps holds ``num_steps`` samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from walkbaby.rl.policy import Actor
from walkbaby.rl.policy import Critic


@dataclass
class PpoCfg:
    num_steps: int = 512
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    desired_kl: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    max_grad_norm: float = 1.0
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 1.0e-2


class RolloutBuffer:
    """One iteration of experience, ``(steps, ...)``, held on the CPU."""

    def __init__(
        self,
        steps: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        image_shape: tuple[int, int, int],
    ):
        self.actor_state = torch.zeros(steps, actor_dim)
        self.critic_state = torch.zeros(steps, critic_dim)
        self.image = torch.zeros(steps, *image_shape, dtype=torch.uint8)
        self.actions = torch.zeros(steps, action_dim)
        self.logprobs = torch.zeros(steps)
        self.values = torch.zeros(steps)
        self.rewards = torch.zeros(steps)
        self.dones = torch.zeros(steps)
        self.advantages = torch.zeros(steps)
        self.returns = torch.zeros(steps)

    @property
    def steps(self) -> int:
        return self.actor_state.shape[0]

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """Generalised advantage estimation.

        A step that ended its episode gets no bootstrap. A timeout ends the
        episode too: the environment has already reset it, so the next stored
        value describes a different episode and must not be credited here.
        """
        advantage = torch.zeros(())
        for step in reversed(range(self.steps)):
            next_values = last_values if step == self.steps - 1 else self.values[step]
            alive = 1.0 - self.dones[step]
            delta = self.rewards[step] + next_values * gamma * alive - self.values[step]
            advantage = delta + gamma * lam * alive * advantage
            self.advantages[step] = advantage
        self.returns = self.advantages + self.values


def update(
    actor: Actor,
    critic: Critic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    cfg: PpoCfg,
    device: torch.device,
) -> dict[str, float]:
    """Run the PPO epochs over one rollout and return the loss metrics."""
    samples = buffer.steps
    batch_size = max(1, samples // cfg.num_mini_batches)

    advantages = buffer.advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    metrics = {
        "value_loss": 0.0,
        "surrogate_loss": 0.0,
        "entropy": 0.0,
        "kl": 0.0,
        "learning_rate": 0.0,
        "grad_norm": 0.0,
    }
    updates = 0

    for _ in range(cfg.num_learning_epochs):
        order = torch.randperm(samples)
        for start in range(0, samples, batch_size):
            index = order[start : start + batch_size]
            state = buffer.actor_state[index].to(device)
            critic_in = buffer.critic_state[index].to(device)
            pixels = buffer.image[index].to(device)
            action = buffer.actions[index].to(device)
            old_logprob = buffer.logprobs[index].to(device)
            old_value = buffer.values[index].to(device)
            target = buffer.returns[index].to(device)
            advantage = advantages[index].to(device)

            distribution = actor.distribution(state, pixels)
            logprob = distribution.log_prob(action).sum(dim=-1)
            entropy = distribution.entropy().sum(dim=-1).mean()
            value = critic(critic_in, pixels)

            ratio = (logprob - old_logprob).exp()
            surrogate = torch.min(
                ratio * advantage,
                ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantage,
            ).mean()
            clipped_value = old_value + (value - old_value).clamp(
                -cfg.clip_param, cfg.clip_param
            )
            value_loss = torch.max(
                (value - target).square(), (clipped_value - target).square()
            ).mean()
            loss = (
                -surrogate
                + cfg.value_loss_coef * value_loss
                - cfg.entropy_coef * entropy
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(actor.parameters()) + list(critic.parameters()), cfg.max_grad_norm
            )
            optimizer.step()

            with torch.no_grad():
                kl = (old_logprob - logprob).mean()
                for group in optimizer.param_groups:
                    if kl > cfg.desired_kl * 2.0:
                        group["lr"] = max(cfg.min_learning_rate, group["lr"] / 1.5)
                    elif kl < cfg.desired_kl / 2.0:
                        group["lr"] = min(cfg.max_learning_rate, group["lr"] * 1.5)

            metrics["value_loss"] += float(value_loss.detach())
            metrics["surrogate_loss"] += float(surrogate.detach())
            metrics["entropy"] += float(entropy.detach())
            metrics["kl"] += float(kl)
            metrics["learning_rate"] += float(optimizer.param_groups[0]["lr"])
            metrics["grad_norm"] += float(grad_norm)
            updates += 1

    return {name: value / max(updates, 1) for name, value in metrics.items()}
