import json

import pytest

pytest.importorskip("lerobot")
import torch

from walkbaby.model import IMAGE
from walkbaby.model import STATE
from walkbaby.model import TASK
from walkbaby.model import build_policy
from walkbaby.model import load_policy


@pytest.mark.parametrize("chunk_size", [1, 5])
def test_act_policy(tmp_path, chunk_size):
    shape = {STATE: (12,), IMAGE: (3, 96, 128), TASK: (3,)}
    obs = {key: torch.rand(2, *dims) for key, dims in shape.items()}
    policy = build_policy(shape, 6 * chunk_size, "cpu", chunk_size=chunk_size)
    actions, log_prob, mean = policy.actor(obs)
    assert actions.shape == (2, 6 * chunk_size) and actions.abs().max() <= 1
    assert log_prob.shape == (2,) and torch.isfinite(log_prob).all()
    (actions.mean() + log_prob.mean()).backward()
    assert policy.actor.queries.weight.grad.norm() > 0
    assert all(p.grad is None for p in policy.encoder_actor.parameters())
    assert policy.encoder_actor is policy.encoder_critic

    policy.eval()
    chunk = policy.predict_action_chunk(obs)
    assert chunk.shape == (2, chunk_size, 6)
    torch.testing.assert_close(chunk.flatten(1), mean.tanh())
    policy.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["type"] == "walkbaby_act_sac"
    saved = load_policy(tmp_path, "cpu")
    assert saved.config.delta_rad == config["delta_rad"] == 0.2
    torch.testing.assert_close(saved.predict_action_chunk(obs), chunk)
    del config["delta_rad"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert load_policy(tmp_path, "cpu").config.delta_rad is None
    config["type"] = "unknown"
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_policy(tmp_path, "cpu")
