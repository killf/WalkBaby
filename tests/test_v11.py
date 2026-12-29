import csv
import json

import mujoco
import numpy as np
import pytest

pytest.importorskip("lerobot")
import torch
from safetensors.torch import load_file

from walkbaby.evaluate import evaluate_episode
from walkbaby.fields import FieldConfig
from walkbaby.fields import LatentField
from walkbaby.fields import ReferenceBank
from walkbaby.fields import actor_objective
from walkbaby.fields import coordinates
from walkbaby.fields import imagine
from walkbaby.joint_world import Trajectory
from walkbaby.model import IMAGE
from walkbaby.model import STATE
from walkbaby.model import TASK
from walkbaby.model import FieldACTPolicy
from walkbaby.model import load_policy
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.train_v11 import train
from walkbaby.world import JOINT
from walkbaby.world import MEMORY
from walkbaby.world import VISUAL

RED = [1., 0., 0.]
BLUE = [0., 0., 1.]


def test_field_directions_color_and_boltzmann_temperature():
    z = torch.tensor([[0.2], [0.2]], requires_grad=True)
    goals = torch.tensor([RED, BLUE])
    field = LatentField(torch.tensor([[0.], [1.], [0.]]), torch.tensor([RED, RED, RED]),
                        torch.tensor([1., 3., 0.]), torch.tensor([0., 0., 1.]), 1)
    reward, novelty, cost = field.evaluate(z, goals, FieldConfig(temperature=0.01, bandwidth=0.3))
    assert reward[1] == cost[1] == 0
    assert reward[0] > 0 and cost[0] > 0
    torch.testing.assert_close(novelty[0], novelty[1])
    # 低温时，远处高进度点主导吸引力。探索和避免异常均远离原点。
    assert torch.autograd.grad(reward.sum(), z, retain_graph=True)[0][0] > 0
    assert torch.autograd.grad(cost.sum(), z, retain_graph=True)[0][0] < 0
    assert (torch.autograd.grad(novelty.sum(), z)[0] > 0).all()
    hot = field.evaluate(z, goals, FieldConfig(temperature=100, bandwidth=0.3))[0]
    assert torch.autograd.grad(hot.sum(), z)[0][0] < 0


def test_no_reward_and_no_incident_still_explores():
    field = LatentField(torch.zeros(2, 1), torch.tensor([RED, BLUE]), torch.zeros(2), torch.zeros(2), 2)
    z = torch.tensor([[0.3]], requires_grad=True)
    reward, novelty, cost = field.evaluate(z, torch.tensor([RED]), FieldConfig())
    assert reward.item() == cost.item() == 0
    assert torch.autograd.grad((reward + novelty - cost).sum(), z)[0].item() > 0


def test_reference_bank_aligns_final_frame_and_reencodes():
    policy = FieldACTPolicy("cpu", 32)
    model = policy.perception
    ep = Trajectory(images=torch.randint(256, (5, 3, 96, 128), dtype=torch.uint8), joints=torch.randn(5, 12),
                    actions=torch.randn(4, 6), goal=torch.tensor(RED), rewards=torch.tensor([1., -1., 0., 3.]),
                    terminal=True)
    bank = ReferenceBank(3, 11)
    bank.add(ep, [(1., 0.), (0., 1.), (0., 0.), (3., 0.)])
    field = bank.encode(model, 1, "cpu")
    assert field.density_count == 1
    assert (field.incidents == 1).sum() == 1 and not (field.progress == 1).any()
    last = field.centers[field.progress == 3]
    expected = coordinates(model.vision(ep.images[-1:].float() / 255), model.joint(ep.joints[-1:]))
    torch.testing.assert_close(last, expected)
    model.joint[-1].bias.add_(1)
    changed = bank.encode(model, 3, "cpu")
    assert not torch.allclose(changed.centers[changed.progress == 3], last)
    assert not changed.centers.requires_grad


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA"))])
def test_imagination_is_causal_and_differentiable(device):
    torch.manual_seed(7)
    policy = FieldACTPolicy(device, 32)
    model = policy.perception
    state = policy.prepare_observation({IMAGE: torch.rand(2, 3, 96, 128, device=device),
                                        STATE: torch.randn(2, 12, device=device), TASK: torch.tensor([RED, BLUE], device=device)})
    pixels = state[VISUAL].clone().requires_grad_()
    _, mu = policy.sample_action({**state, VISUAL: pixels})
    assert torch.autograd.grad(mu.sum(), pixels)[0].norm() > 0
    action = torch.randn(2, 6, device=device, requires_grad=True)
    nxt = imagine(model, state, action)
    expected = model.world.observe(nxt[VISUAL][:, None], nxt[JOINT][:, None], model.action(action)[:, None], state[MEMORY])
    torch.testing.assert_close(nxt[MEMORY], expected[:, 0])
    assert torch.autograd.grad(nxt[MEMORY].sum(), action)[0].norm() > 0
    field = LatentField(coordinates(state[VISUAL], state[JOINT]), state[TASK], torch.ones(2, device=device),
                        torch.zeros(2, device=device), 2)
    actions = []
    handle = model.action.register_forward_pre_hook(lambda module, args: actions.append(args[0]))
    loss, _ = actor_objective(policy, state, field, FieldConfig(horizon=3, exploration=0, incident_weight=0, mean_penalty=0))
    handle.remove()
    assert len(actions) == 3
    # 仅靠末帧吸引势，三个时刻的动作都必须得到梯度。
    for a in actions:
        a.retain_grad()
    loss.backward()
    assert all(torch.isfinite(a.grad).all() and a.grad.norm() > 0 for a in actions)
    assert policy.actor.head.weight.grad.norm() > 0
    assert policy.actor.encoder.goal[0].weight.grad.norm() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("kwargs", [{"horizon": 0}, {"references": -1}, {"temperature": 0}, {"bandwidth": float("nan")}, {"exploration": -1}])
def test_invalid_fields(kwargs):
    with pytest.raises(ValueError):
        FieldConfig(**kwargs)


def test_train_v11_reload_and_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(mujoco, "Renderer", lambda *args, **kwargs: None)
    monkeypatch.setattr(PickCubeEnv, "render", lambda env: np.full((96, 128, 3), env.current_step, np.uint8))
    out = tmp_path / "field"
    policy = train(steps=26, device="cpu", out=out, batch_size=4, buffer_capacity=12, save_every=10,
                   warmup_episodes=1, field=FieldConfig(horizon=2, references=6))
    rows = list(csv.DictReader((out / "progress.csv").read_text().splitlines()))
    assert [r["end_reason"] for r in rows] == ["timeout", "budget"]
    assert [int(r["world_updates"]) for r in rows] == [1, 2]
    assert int(rows[-1]["updates"]) == 6 and float(rows[-1]["grad_norm"]) > 0
    assert not any(out.rglob("critic.safetensors"))
    assert json.loads((out / "v11.json").read_text())["field"]["horizon"] == 2
    before = load_file(out / "checkpoints/20/model.safetensors")
    after = load_policy(out, "cpu")
    assert {key.split(".")[0] for key in before} == {"actor", "perception"}
    for key in ("actor.head.weight", "perception.world.transition.0.weight"):
        assert not torch.equal(before[key], after.get_parameter(key))
    for key, value in after.state_dict().items():
        assert torch.equal(value, policy.get_parameter(key))
    with PickCubeEnv(height=96, width=128, max_steps=3) as env:
        assert evaluate_episode(env, after, 1000, False, "cpu")["steps"] == 3
    with pytest.raises(FileExistsError):
        train(1, "cpu", out)
