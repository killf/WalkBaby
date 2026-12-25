import pytest

pytest.importorskip("lerobot")
import torch

from walkbaby.train import HORIZON
from walkbaby.train import IMAGE
from walkbaby.train import PRIVILEGED
from walkbaby.train import STATE
from walkbaby.train import TASK
from walkbaby.train import ACTSACPolicy
from walkbaby.train import build_policy


def test_act_policy(tmp_path):
    shape = {STATE: (12,), IMAGE: (3, 96, 128), TASK: (3,)}
    obs = {key: torch.rand(2, *dims) for key, dims in shape.items()}
    policy = build_policy(shape, 6 * HORIZON, "cpu")
    actions, log_prob, mean = policy.actor(obs)
    assert actions.shape == (2, 30) and actions.abs().max() <= 1
    assert log_prob.shape == (2,) and torch.isfinite(log_prob).all()
    (actions.mean() + log_prob.mean()).backward()
    assert policy.actor.queries.weight.grad.norm() > 0
    assert all(p.grad is None for p in policy.encoder_actor.parameters())

    policy.eval()
    chunk = policy.predict_action_chunk(obs)
    assert chunk.shape == (2, 5, 6)
    torch.testing.assert_close(chunk.flatten(1), mean.tanh())
    torch.testing.assert_close(policy.predict_action_chunk({**obs, PRIVILEGED: torch.rand(2, 6)}), chunk)
    policy.save_pretrained(tmp_path)
    saved = ACTSACPolicy.from_pretrained(tmp_path, local_files_only=True, strict=True)
    torch.testing.assert_close(saved.predict_action_chunk(obs), chunk)
