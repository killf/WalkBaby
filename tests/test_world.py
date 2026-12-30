import csv
import json

import mujoco
import numpy as np
import pytest

pytest.importorskip("lerobot")
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file

from walkbaby import train as sac
from walkbaby.critic_warmup import WarmupConfig
from walkbaby.evaluate import evaluate_episode
from walkbaby.joint_world import JointReplay
from walkbaby.joint_world import encode_batch
from walkbaby.model import IMAGE
from walkbaby.model import STATE
from walkbaby.model import TASK
from walkbaby.model import build_policy
from walkbaby.model import load_policy
from walkbaby.pretrain_world import Episode
from walkbaby.pretrain_world import TargetEncoders
from walkbaby.pretrain_world import dynamics_errors
from walkbaby.pretrain_world import pretrain
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.world import ACTION_SIZE
from walkbaby.world import JOINT
from walkbaby.world import JOINT_SIZE
from walkbaby.world import MEMORY
from walkbaby.world import VISUAL
from walkbaby.world import Perception


def test_independent_task_encoders(tmp_path):
    path = tmp_path / "perception.safetensors"
    save_file(Perception().state_dict(), path)
    shape = {IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}
    policy = build_policy(shape, 6, "cpu", world_model=path)
    alg = sac.make_sac(policy)
    actor = policy.encoder_actor.goal
    critic = policy.encoder_critic.goal
    target = alg.critic_target.encoder.goal
    assert critic is alg.critic_ensemble.encoder.goal
    assert not set(policy.actor.parameters()) & set(alg.critic_ensemble.parameters())
    assert not set(target.parameters()) & set(critic.parameters())
    assert all(not p.requires_grad for p in target.parameters())
    assert "task" not in alg.optimizers
    for name, module in (("actor", actor), ("critic", critic)):
        params = {p for group in alg.optimizers[name].param_groups for p in group["params"]}
        assert set(module.parameters()) <= params

    raw = {key: torch.rand(4, *dims) for key, dims in shape.items()}
    raw[TASK] = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.]])
    obs = policy.prepare_observation(raw)
    batch = dict(state=obs, action=torch.rand(4, 6), next_state=obs, done=torch.ones(4), reward=torch.arange(4.))
    initial_actions = policy.predict_action_chunk(obs)
    before = critic[0].weight.detach().clone()
    alg._compute_loss_critic(batch).backward()
    assert critic[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in policy.actor.parameters())
    alg.optimizers["critic"].step()
    assert not torch.equal(critic[0].weight, before)
    assert torch.equal(policy.predict_action_chunk(obs), initial_actions)
    alg.optimizers["critic"].zero_grad(set_to_none=True)

    q_before = alg.critic_ensemble(obs, batch["action"]).detach()
    actor_before = actor[0].weight.detach().clone()
    alg._compute_loss_actor(batch).backward()
    assert actor[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in alg.critic_ensemble.parameters())
    alg.optimizers["actor"].step()
    assert not torch.equal(actor[0].weight, actor_before)
    assert torch.equal(alg.critic_ensemble(obs, batch["action"]), q_before)
    alg._update_target_networks()
    torch.testing.assert_close(target[0].weight, before.lerp(critic[0].weight, alg.config.critic_target_update_weight))


def test_legacy_shared_task_loading(tmp_path):
    from walkbaby.critic_warmup import _policy_weights

    path = tmp_path / "perception.safetensors"
    save_file(Perception().state_dict(), path)
    shape = {IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}
    legacy = build_policy(shape, 6, "cpu", world_model=path)
    legacy.encoder_critic.goal = legacy.encoder_actor.goal
    legacy.config.shared_task_encoder = True
    legacy.save_pretrained(tmp_path / "old")
    migrated = load_policy(tmp_path / "old", "cpu")
    assert not migrated.config.shared_task_encoder
    for a, b in zip(migrated.encoder_actor.goal.parameters(), migrated.encoder_critic.goal.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    migrated.save_pretrained(tmp_path / "new")
    old, new = _policy_weights(tmp_path / "old"), _policy_weights(tmp_path / "new")
    assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)


def test_world_history_matches_causal_rollout():
    model = Perception()
    images = torch.rand(2, 4, 3, 96, 128)
    actions = torch.rand(2, 3, 6)
    joints = torch.rand(2, 4, 12)
    frames = model.vision(images.flatten(0, 1)).unflatten(0, (2, 4))
    prev = torch.cat([torch.zeros(2, 1, ACTION_SIZE), model.action(actions)], dim=1)
    expected = model.world.observe(frames, model.joint(joints), prev)
    memory = None
    for t in range(4):
        z, q, memory = model.step(images[:, t], joints[:, t], memory, actions[:, t-1] if t else None)
        torch.testing.assert_close(q, model.joint(joints[:, t]))
        assert not z.requires_grad and not memory.requires_grad
        torch.testing.assert_close(memory, expected[:, t])
    _, _, first = model.step(images[:, 0], joints[:, 0])
    torch.testing.assert_close(first, expected[:, 0])
    changed = prev.clone()
    changed[:, 2] += 1
    other = model.world.observe(frames, model.joint(joints), changed)
    torch.testing.assert_close(other[:, :2], expected[:, :2])
    assert not torch.equal(other[:, 2], expected[:, 2])
    with pytest.raises(ValueError):
        model.step(images[:, 0], joints[:, 0], memory)


def test_dynamics_mask_and_action_alignment():
    model = Perception()
    teacher = TargetEncoders(model)
    episodes = [Episode(torch.randint(256, (n+1, 3, 96, 128), dtype=torch.uint8), torch.rand(n+1, 12), torch.rand(n, 6))
                for n in [1, 4]]
    errors = dynamics_errors(model, episodes, "cpu", teacher)
    separate = [dynamics_errors(model, [ep], "cpu", teacher) for ep in episodes]
    torch.testing.assert_close(errors[:4], (separate[0][:4] + 4 * separate[1][:4]) / 5)
    one = episodes[0]
    z = model.vision(one.images.float() / 255)
    q = model.joint(one.joints)
    h = model.world.observe(z[None, :1], q[None, :1], torch.zeros(1, 1, ACTION_SIZE))
    predicted_z, predicted_q = model.world.predict(h[0], model.action(one.actions), z[:1], q[:1])
    torch.testing.assert_close(separate[0][0], (predicted_z - z[1:]).square().mean())
    torch.testing.assert_close(separate[0][1], (predicted_q - q[1:]).square().mean())
    # 只用未来状态预测误差反传，排除辅助正则项单独制造的梯度。
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    errors[:2].sum().backward()
    assert model.world.history.weight_ih_l0.grad.norm() > 0
    assert model.world.visual_delta[-1].weight.grad.norm() > 0
    assert model.world.joint_delta.weight.grad.norm() > 0
    for module in (model.vision, model.joint, model.action):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())
    optim.step()
    for name in ("vision", "joint", "action"):
        assert any(not torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if k.startswith(name + "."))
    assert all(p.grad is None and torch.equal(p, snapshot[k]) for k, p in teacher.named_parameters())
    teacher.update(model, rate=0.5)
    for k, p in teacher.named_parameters():
        torch.testing.assert_close(p, (snapshot[k] + model.get_parameter(k)) / 2)


def test_world_pretrain_sac_reload_and_warmup(monkeypatch, tmp_path):
    class Renderer:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", Renderer)
    monkeypatch.setattr(PickCubeEnv, "render", lambda env: np.full((96, 128, 3), env.current_step, np.uint8))
    monkeypatch.setattr(mujoco, "mj_step", lambda *args: None)
    data = tmp_path / "data"
    pretrain(data, episodes=2, validation=1, max_steps=3, world_epochs=2, delta_rad=0.07)
    world = data / "perception.safetensors"
    original = load_file(world)
    for name in ("vision", "joint", "action"):
        for key, value in load_file(data / f"{name}.safetensors").items():
            assert torch.equal(value, original[f"{name}.{key}"])
    with (data / "world.csv").open() as log:
        assert len(list(csv.DictReader(log))) == 2
    other = tmp_path / "world-only"
    pretrain(other, seed=500, episodes=1, validation=1, max_steps=3, world_epochs=1, vision_from=data / "vision.safetensors")
    assert not (other / "vision.csv").exists()
    assert any(not torch.equal(v, original["vision." + k]) for k, v in load_file(other / "vision.safetensors").items())

    transitions = []
    weights = []
    make_sac = sac.make_sac
    add = sac.ReplayBuffer.add

    def record(buffer, **data):
        transitions.append(data)
        assert not buffer.use_drq
        add(buffer, **data)

    def check(policy, *args):
        algorithm = make_sac(policy, *args)
        frozen = set(policy.perception.parameters())
        for opt in algorithm.optimizers.values():
            for group in opt.param_groups:
                assert not frozen.intersection(group["params"])
        assert policy.encoder_actor is not policy.encoder_critic
        for m in (policy.actor.head, policy.encoder_actor.memory, policy.encoder_critic.memory, *algorithm.critic_ensemble.critics):
            weights.append((m, [p.detach().clone() for p in m.parameters()]))
        return algorithm

    monkeypatch.setattr(sac.ReplayBuffer, "add", record)
    monkeypatch.setattr(sac, "make_sac", check)
    out = tmp_path / "sac"
    policy = sac.train(9, "cpu", out, world_model=world, joint_world=False, batch_size=3, max_steps=4)
    assert policy.config.delta_rad == 0.07
    with pytest.raises(ValueError, match="delta-rad"):
        sac.build_policy({IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}, 6, "cpu", world_model=world, delta_rad=0.1)
    assert not policy.perception.training
    assert all(not p.requires_grad and p.grad is None for p in policy.perception.parameters())
    assert all(torch.equal(original[k], v) for k, v in policy.perception.state_dict().items())
    for layer, before in weights:
        assert any(not torch.equal(p, v) for p, v in zip(layer.parameters(), before, strict=True))
    initial = transitions[0]["state"]
    assert initial[JOINT].shape == (1, JOINT_SIZE)
    assert set(initial) == {TASK, JOINT, VISUAL, MEMORY} and IMAGE not in initial
    assert torch.equal(transitions[1]["next_state"][MEMORY], transitions[2]["state"][MEMORY])
    assert not torch.equal(transitions[3]["next_state"][MEMORY], transitions[4]["state"][MEMORY])
    torch.testing.assert_close(initial[MEMORY], transitions[4]["state"][MEMORY])
    world.unlink()
    loaded = load_policy(out, "cpu")
    assert loaded.encoder_actor.goal is not loaded.encoder_critic.goal
    torch.testing.assert_close(loaded.encoder_critic.goal[0].weight, policy.encoder_critic.goal[0].weight)
    torch.testing.assert_close(loaded.encoder_actor.goal[0].weight, policy.encoder_actor.goal[0].weight)
    torch.testing.assert_close(loaded.predict_action_chunk(initial), policy.eval().predict_action_chunk(initial))
    with PickCubeEnv(height=96, width=128, max_steps=3) as env:
        assert evaluate_episode(env, loaded, 111, False, "cpu")["steps"] == 3
    monkeypatch.setattr(sac, "WarmupConfig", lambda: WarmupConfig(episodes=1, q1_samples=3, epochs_per_round=1))
    resumed = sac.train(3, "cpu", tmp_path / "warmup", init_from=out, critic_warmup=True, max_steps=3, batch_size=3)
    assert resumed.config.delta_rad == 0.07
    assert all(torch.equal(original[k], v) for k, v in resumed.perception.state_dict().items())


def test_packed_gru_save_and_reload(tmp_path):
    shape = {IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}
    policy = build_policy(shape, 6, "cpu", joint_world=True)
    gru = policy.perception.world.history
    # CPU 上模拟 cuDNN 的连续参数存储，保存过程不能改变原来的参数布局。
    packed = torch.nn.utils.parameters_to_vector(gru.parameters())
    torch.nn.utils.vector_to_parameters(packed, gru.parameters())
    policy.save_pretrained(tmp_path)
    loaded = load_policy(tmp_path, "cpu")
    for name, tensor in gru.named_parameters():
        assert tensor.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
        assert torch.equal(tensor, loaded.perception.world.history.get_parameter(name))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_cuda_joint_checkpoints(tmp_path):
    policy = sac.train(88, "cuda", tmp_path, curriculum=True, long_transport=True, joint_world=True, save_every=80)
    with (tmp_path / "progress.csv").open() as log:
        last = list(csv.DictReader(log))[-1]
    assert int(last["world_updates"]) > 0 and int(last["updates"]) > 0
    for path in (tmp_path / "checkpoints" / "80", tmp_path):
        restored = load_policy(path, "cuda").eval()
        assert (path / "critic.safetensors").is_file()
        with PickCubeEnv(height=96, width=128, max_steps=3) as env:
            assert evaluate_episode(env, restored, 1000, False, "cuda")["steps"] == 3
    for key, tensor in policy.state_dict().items():
        assert torch.equal(tensor, restored.get_parameter(key))


def test_joint_training_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(PickCubeEnv, "render", lambda env: np.full((96, 128, 3), env.current_step, np.uint8))
    path = tmp_path / "perception.safetensors"
    original = Perception().state_dict()
    save_file(original, path)
    out = tmp_path / "joint"
    policy = sac.train(12, "cpu", out, world_model=path, batch_size=4, max_steps=4, buffer_capacity=7)
    assert policy.config.delta_rad is None  # 无动作元数据的世界模型使用旧版绝对控制。
    with (out / "progress.csv").open() as log:
        rows = list(csv.DictReader(log))
    config = json.loads((out / "sac.json").read_text())
    assert config["replay_positive_fraction"] == config["replay_negative_fraction"] == 0.2
    assert config["replay_recent_fraction"] == 0.6
    assert config["replay_rank_by"] == {"positive_reward": "desc", "negative_reward": "asc"}
    for row in rows:
        assert float(row["positive_reward"]) >= 0 >= float(row["negative_reward"])
        assert float(row["positive_reward"]) + float(row["negative_reward"]) == float(row["total_reward"])
    assert [int(row["replay_episodes"]) for row in rows] == [1, 2, 2]
    assert float(rows[-1]["replay_max_return"]) == max(float(row["total_reward"]) for row in rows[-2:])
    assert [int(row["world_updates"]) for row in rows] == [1, 2, 3]
    assert int(rows[-1]["updates"]) == 9
    assert np.isfinite([float(row["world_loss"]) for row in rows]).all()
    assert all(not p.requires_grad and p.grad is None for p in policy.perception.parameters())
    saved = load_policy(out, "cpu").perception.state_dict()
    for name in ("vision", "joint", "action", "world"):
        assert any(not torch.equal(v, original[k]) for k, v in saved.items() if k.startswith(name + "."))
    for k, value in policy.perception.state_dict().items():
        assert torch.equal(saved[k], value)


def test_joint_replay_recomputes_causal_memory_and_preserves_terminals():
    shape = {IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}
    policy = build_policy(shape, 6, "cpu", joint_world=True)
    model = policy.perception
    replay = JointReplay(model, 4, "cpu", seed=3)
    sequences = []
    for length, terminal in ((3, True), (2, False)):
        goal = torch.rand(1, 3)
        frames = [{IMAGE: torch.randint(256, (1, 3, 96, 128)).float() / 255,
                   STATE: torch.randn(1, 12), TASK: goal} for _ in range(length + 1)]
        actions = torch.randn(length, 6)
        sequences.append((frames, actions))
        for i in range(length):
            end = i == length - 1
            replay.append(frames[i], actions[i:i+1], i + 1, frames[i+1], end and terminal, last=end, learn=False)
    assert len(replay) == 4
    assert not any(p.requires_grad for p in model.parameters())
    # 模拟权重已经变化，验证抽样时从每局首帧按新权重恢复记忆。
    model.world.history.bias_ih_l0.add_(0.3)
    batch = encode_batch(model, replay.episodes, [0, 0, 1, 1], [1, 2, 0, 1], "cpu")
    assert batch["done"].tolist() == [0., 1., 0., 0.]
    assert batch["reward"].tolist() == [2., 3., 1., 2.]
    for index, (frames, actions) in enumerate(sequences):
        states = [policy.prepare_observation(frames[0])]
        for i, action in enumerate(actions):
            states.append(policy.prepare_observation(frames[i+1], states[-1], action[None]))
        for key in ("state", "next_state"):
            offset = int(key == "next_state")
            for k, v in batch[key].items():
                expected = torch.cat([obs[k] for obs in states[len(actions)-2+offset:len(actions)+offset]])
                torch.testing.assert_close(v[2*index:2*index+2], expected)
                assert not v.requires_grad
    sample = replay.sample(128)
    assert not ((sample["action"] == sequences[0][1][0]).all(dim=1)).any()


def _add_episode(replay, number, rewards, *, learn=False):
    obs = {IMAGE: torch.zeros(1, 3, 96, 128), STATE: torch.zeros(1, 12), TASK: torch.zeros(1, 3)}
    for t, reward in enumerate(rewards):
        action = torch.zeros(1, 6)
        action[0, :2] = torch.tensor([number, t])
        replay.append(obs, action, reward, obs, t == len(rewards) - 1, learn=learn)


def test_replay_preserves_both_reward_extremes_and_recent_episodes(monkeypatch):
    replay = JointReplay(Perception(), 20, "cpu", seed=3)
    rewards = [(4, -4), (8, -8), (-2, -4), (-5, 0), (6, 0), (6, 0), (1, -1)] + [(-1, 0)] * 5 + [(9, 0)]
    for i, pair in enumerate(rewards):
        _add_episode(replay, i, pair)
    assert len(replay) == 20
    # 第 1 局双榜第一但只占一个位置。正向保留 1、5，负向递补为 2、3，最近六局不参与排名。
    assert [int(ep.actions[0, 0]) for ep in replay.episodes] == [1, 2, 3, 5, *range(7, 13)]
    first = replay.episodes[0]
    assert (first.positive_reward, first.negative_reward, first.total_reward) == (8, -8, 0)
    assert replay.episodes[1].negative_reward == -6
    for i in range(13, 21):
        _add_episode(replay, i, (-1, 0))
    assert [int(ep.actions[0, 0]) for ep in replay.episodes] == [1, 2, 3, 12, *range(15, 21)]
    # 回放给 SAC 的仍是各步原始奖励，两个榜单的轨迹均可抽到。
    batch = replay.sample(1024)
    samples = {tuple(pair): r for pair, r in zip(batch["action"][:, :2].tolist(), batch["reward"].tolist(), strict=True)}
    assert (samples[1, 0], samples[1, 1], samples[2, 0], samples[2, 1]) == (8, -8, -2, -4)

    # 世界模型的历史采样也能选到超过最近窗口的高分回合。
    seen = []
    def record_batch(model, episodes, *args):
        seen.append([int(ep.actions[0, 0]) for ep in episodes])
        return [0.] * 8

    monkeypatch.setattr("walkbaby.joint_world.world_epoch", record_batch)
    for i in range(21, 61):
        _add_episode(replay, i, (-1, 0), learn=True)
    assert [pair[0] for pair in seen] == list(range(21, 61))
    assert {1, 2} <= {pair[1] for pair in seen}


def test_replay_signed_totals_and_missing_ranking():
    replay = JointReplay(Perception(), 15, "cpu", seed=4)
    # 正向按总量而非单步峰值或次数排序，负向同分保留较新的一局。
    for i, rewards in enumerate([(1.5, 1, 0), (2, 0, 0), (0.5, 0.5, 0.5), (-3, 0, 0), (-1, -2, 0)]):
        _add_episode(replay, i, rewards)
    for i in range(5, 10):
        _add_episode(replay, i, (0, 0, 0))
    assert [int(ep.actions[0, 0]) for ep in replay.episodes] == [0, 4, 7, 8, 9]
    assert replay.episodes[0].positive_reward == 2.5
    negative_only = JointReplay(Perception(), 5, "cpu", seed=4)
    for i in range(10):
        _add_episode(negative_only, i, (-2 if i == 0 else -1,))
    assert [int(ep.actions[0, 0]) for ep in negative_only.episodes] == [0, 6, 7, 8, 9]


@pytest.mark.parametrize("fraction", [-0.1, 0.5, 0.8])
def test_replay_reserves_space_for_recent_episodes(fraction):
    with pytest.raises(ValueError):
        JointReplay(Perception(), 5, "cpu", seed=3, top_fraction=fraction)


def test_replay_variable_length_boundary_keeps_high_return_episode():
    replay = JointReplay(Perception(), 11, "cpu", seed=4)
    for i in range(6):
        _add_episode(replay, i, (3 if i == 0 else 0, 0))
    # 最旧的高分局完整保留，第二局首步只用于恢复记忆，最后四局全部可用。
    assert len(replay) == 11
    assert len(replay.episodes) == 6
    batch = replay.sample(512)
    samples = {tuple(pair) for pair in batch["action"][:, :2].tolist()}
    assert samples == {(i, t) for i in range(6) for t in range(2)} - {(1, 0)}
    assert torch.equal(batch["done"], batch["action"][:, 1])
    _add_episode(replay, 6, (0, 0, 0))
    assert len(replay) == 11
    assert [int(ep.actions[0, 0]) for ep in replay.episodes] == [0, 3, 4, 5, 6]


def test_replay_fifo_when_top_fraction_is_zero_or_returns_are_equal():
    for fraction, first in [(0., 7), (0.2, 0)]:
        replay = JointReplay(Perception(), 5, "cpu", seed=3, top_fraction=fraction)
        for i in range(12):
            _add_episode(replay, i, (first if i == 0 else 0,))
        assert [int(ep.actions[0, 0]) for ep in replay.episodes] == list(range(7, 12))
