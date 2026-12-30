import csv
import json

import mujoco
import numpy as np
import pytest

pytest.importorskip("lerobot")
import torch

from walkbaby import train as sac
from walkbaby.evaluate import evaluate_episode
from walkbaby.evaluate import motion_metrics
from walkbaby.model import IMAGE
from walkbaby.model import STATE
from walkbaby.model import TASK
from walkbaby.model import ACTSACPolicy
from walkbaby.model import load_policy
from walkbaby.rollout import SuccessPool
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.tasks.pick_cube import PickCubeReward


@pytest.fixture
def renderer(monkeypatch):
    class Renderer:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", Renderer)
    monkeypatch.setattr(PickCubeEnv, "render", lambda env: np.full((96, 128, 3), env.current_step, np.uint8))


def test_sac_window_and_reward(renderer, monkeypatch, tmp_path):
    transitions = []
    original_add = sac.ReplayBuffer.add
    original_step = PickCubeEnv.step
    scores = []

    def record(buffer, **transition):
        transitions.append(transition)
        original_add(buffer, **transition)

    def step(env, action):
        result = original_step(env, action)
        scores.append(env.task_reward.total_reward)
        return result

    # 固定指令，避免随机策略碰倒桶而提前结束，单独验证时间上限。
    monkeypatch.setattr(ACTSACPolicy, "select_action", lambda self, state: torch.zeros(1, 6))
    monkeypatch.setattr(sac.ReplayBuffer, "add", record)
    monkeypatch.setattr(PickCubeEnv, "step", step)
    # 第 5 步发现，随后丢失。第一次转移的奖励不能继承上一局的末分。
    monkeypatch.setattr(PickCubeReward, "_view",
                        lambda self, points, ids: np.full(len(points), self.env.current_step in (5, 6, 25)))
    sac.train(26, "cpu", tmp_path, max_steps=25)
    assert len(transitions) == 26
    assert [i for i, t in enumerate(transitions) if t["done"]] == [24]
    assert transitions[24]["truncated"]
    assert transitions[24]["next_state"][IMAGE].mean().item() == pytest.approx(25 / 255)
    assert transitions[25]["state"][IMAGE].count_nonzero() == 0
    assert [t["reward"] for t in transitions[:25]] == pytest.approx(np.diff([0.0, *scores[:25]]))
    assert sum(t["reward"] for t in transitions[:25]) == pytest.approx(scores[24])
    assert transitions[25]["reward"] == pytest.approx(scores[25])
    assert any(t["reward"] != 0 for t in transitions)
    with (tmp_path / "progress.csv").open() as log:
        first, second = csv.DictReader(log)
    assert first["end_reason"] == "timeout" and second["end_reason"] == "budget"
    assert first["episode_limit"] == second["episode_limit"] == "25"
    assert float(first["total_reward"]) == pytest.approx(scores[24])
    assert int(second["updates"]) == 0
    assert [i + 1 for i, t in enumerate(transitions) if t["reward"] != 0] == [5, 7, 25]
    assert first["positive_steps"] == "2" and first["negative_steps"] == "1"
    with pytest.raises(FileExistsError):
        sac.train(1, "cpu", tmp_path)


def test_random_window_and_independent_scene_seeds(renderer, monkeypatch, tmp_path):
    monkeypatch.setattr(mujoco, "mj_step", lambda *args: None)
    monkeypatch.setattr(ACTSACPolicy, "select_action", lambda self, state: torch.zeros(1, 6))
    original_add = sac.ReplayBuffer.add
    terminal_steps = []

    def record(buffer, **transition):
        assert set(transition["state"]) == set(transition["next_state"]) == {IMAGE, STATE, TASK}
        if transition["done"]:
            assert transition["truncated"]
            terminal_steps.append(len(buffer) + 1)
        original_add(buffer, **transition)

    monkeypatch.setattr(sac.ReplayBuffer, "add", record)
    sac.train(245, "cpu", tmp_path, batch_size=256)
    settings = json.loads((tmp_path / "sac.json").read_text())
    assert settings["rollout_distribution"] == "uniform_integer"
    assert (settings["rollout_min_seconds"], settings["rollout_max_seconds"]) == (1, 5)
    with (tmp_path / "progress.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [int(row["episode_limit"]) for row in rows] == [91, 93, 60, 49]
    assert [int(row["episode_step"]) for row in rows] == [91, 93, 60, 1]
    assert terminal_steps == [91, 184, 244]
    assert rows[-1]["end_reason"] == "budget"
    scenes = np.random.default_rng(np.random.SeedSequence(0).spawn(1)[0])
    assert [int(row["scene_seed"]) for row in rows] == [0, *scenes.integers(2**32, 2**63, size=3)]


@pytest.mark.parametrize("low, high", [(0, 125), (25, 24)])
def test_invalid_episode_window(tmp_path, low, high):
    with pytest.raises(ValueError, match="min_steps"):
        sac.train(1, "cpu", tmp_path, min_steps=low, max_steps=high)


def test_sac_optimizes_and_reloads_policy(renderer, monkeypatch, tmp_path):
    original = sac.make_sac
    weights = []

    def make_sac(policy):
        algorithm = original(policy)
        online = algorithm.critic_ensemble
        target = algorithm.critic_target
        assert online.encoder is policy.actor.encoder
        assert online.encoder is not target.encoder
        assert not any(p.requires_grad for p in target.parameters())
        for module in (policy.actor.head, online.encoder, online.critics, target.encoder):
            weights.append((module, [p.detach().clone() for p in module.parameters()]))
        return algorithm

    monkeypatch.setattr(sac, "make_sac", make_sac)
    policy = sac.train(7, "cpu", tmp_path, max_steps=3, batch_size=4, buffer_capacity=5, save_every=6)
    for module, before in weights:
        assert any(not torch.equal(p, old) for p, old in zip(module.parameters(), before, strict=True))
    config = json.loads((tmp_path / "sac.json").read_text())
    assert config["reward_version"] == "sparse_v7" and config["reward_mode"] == "sparse"
    assert config["num_critics"] == 2 and config["discount"] == 1
    with (tmp_path / "progress.csv").open() as log:
        last = list(csv.DictReader(log))[-1]
    assert int(last["updates"]) == 4 and int(last["buffer_size"]) == 5
    assert float(last["temperature"]) != config["temperature_init"]
    assert (tmp_path / "checkpoints/6/model.safetensors").is_file()
    loaded = load_policy(tmp_path, "cpu")
    assert isinstance(loaded, ACTSACPolicy)
    obs = {STATE: torch.rand(2, 12), IMAGE: torch.rand(2, 3, 96, 128), TASK: torch.rand(2, 3)}
    assert set(loaded.config.input_features) == set(obs)
    chunk = loaded.predict_action_chunk(obs)
    assert chunk.shape == (2, 1, 6)
    torch.testing.assert_close(chunk, policy.eval().predict_action_chunk(obs))


def test_delta_commands_match_training_replay_and_evaluation(renderer, monkeypatch, tmp_path):
    command = torch.tensor([[0.5, -0.25, 0.75, -1., 0., 1.]])
    monkeypatch.setattr(ACTSACPolicy, "select_action", lambda self, state: command)
    monkeypatch.setattr(ACTSACPolicy, "predict_action_chunk", lambda self, state: command[:, None])
    controls, replayed = [], []
    original_step, original_store = PickCubeEnv.step, sac.JointReplay._store

    def step(env, action):
        result = original_step(env, action)
        controls.append(env.d.ctrl.copy())
        return result

    def store(buffer, episode):
        replayed.append(episode.actions)
        original_store(buffer, episode)

    monkeypatch.setattr(PickCubeEnv, "step", step)
    monkeypatch.setattr(sac.JointReplay, "_store", store)
    sac.train(4, "cpu", tmp_path, max_steps=2, joint_world=True, delta_rad=0.08, save_every=2)
    assert json.loads((tmp_path / "sac.json").read_text())["delta_rad"] == 0.08
    expected = np.arange(1, 3)[:, None] * 0.08 * command.numpy()
    np.testing.assert_allclose(controls, np.tile(expected, (2, 1)))
    torch.testing.assert_close(torch.cat(replayed), command.repeat(4, 1))

    policy = load_policy(tmp_path / "checkpoints/2", "cpu")
    with PickCubeEnv(height=96, width=128, max_steps=2) as env:
        evaluate_episode(env, policy, 17, True, "cpu")
        np.testing.assert_allclose(controls[-2:], expected + [0, -0.5, 0.2, 1.5, 0, 0.3])
        policy.config.delta_rad = None
        evaluate_episode(env, policy, 17, False, "cpu")
        low, high = env.m.jnt_range[:6].T
        np.testing.assert_allclose(env.d.ctrl, (command[0].numpy() + 1) * (high - low) / 2 + low)
    with pytest.raises(ValueError, match="delta-rad"):
        sac.train(1, "cpu", tmp_path / "incompatible", init_from=tmp_path, delta_rad=0.05)


def test_motion_metrics():
    values = motion_metrics([[0.], [0.5], [-0.5], [-0.5]], [[0.], [1.], [3.], [0.], [0.]], [True, False, True, False])
    assert values["within_pairs"] == 2 and values["between_pairs"] == 1
    assert values["within_action_mae"] == 0.25 and values["within_action_mse"] == 0.125
    assert values["between_action_mae"] == 1 and values["between_action_mse"] == 1
    assert values["within_joint_rad_mae"] == 1 and values["between_joint_rad_mse"] == 9
    assert values["action_range"] == 1 and values["joint_range_rad"] == 3
    single = motion_metrics([[1.]], [[0.], [0.]], [True])
    assert single["between_action_mae"] is None and single["within_action_mae"] is None


def test_deterministic_evaluation_and_render_option(renderer):
    with PickCubeEnv(height=96, width=128, offsamples=0, max_steps=7) as evaluation:
        evaluation.reset(seed=17)
        obs = sac.observe(evaluation, "cpu")
        policy = sac.build_policy({k: v.shape[1:] for k, v in obs.items()}, 30, "cpu", chunk_size=5).eval()
        first = evaluate_episode(evaluation, policy, 17, False, "cpu")
        assert evaluation.m.vis.quality.offsamples == 0
        assert first["within_pairs"] == 5 and first["between_pairs"] == 1
        assert first == evaluate_episode(evaluation, policy, 17, False, "cpu")


def test_success_pool_is_unique_and_can_disable_replay(tmp_path):
    pool = SuccessPool(tmp_path, 0, 0)
    assert pool.choose(7) == (7, False)
    pool.add(7)
    pool.add(7)
    assert pool.seeds == [7]
    assert pool.choose(99) == (99, False)
    with pytest.raises(ValueError):
        SuccessPool(tmp_path, 0, 1.01)

    restored = SuccessPool(tmp_path, 0, 1, pool.path)
    assert restored.choose(99) == (7, True)


@pytest.mark.parametrize("long_transport, final_window", [(False, (25, 125)), (True, (100, 250))])
def test_curriculum_changes_window_only_after_episode(renderer, monkeypatch, tmp_path, long_transport, final_window):
    with pytest.raises(ValueError, match="curriculum"):
        sac.train(100, "cpu", tmp_path, max_steps=25, curriculum=True)

    monkeypatch.setattr("walkbaby.curriculum.BLOCK_SIZE", 1)
    monkeypatch.setattr(mujoco, "mj_step", lambda *args: None)
    monkeypatch.setattr(ACTSACPolicy, "select_action", lambda self, state: torch.zeros(1, 6))
    original_step = PickCubeEnv.step

    def complete_skill(env, action):
        result = original_step(env, action)
        if result[3]:
            env.task_reward._last_seen = env.current_step
            env.task_reward.progress = 4
            env.task_reward.lifted = True
        return result

    monkeypatch.setattr(PickCubeEnv, "step", complete_skill)
    rng = np.random.default_rng(np.random.SeedSequence(0).spawn(2)[1])
    limits = [int(rng.integers(lo, hi + 1)) for lo, hi in [(13, 25)] * 2 + [(25, 50)] * 2 + [(25, 75)] * 2 + [final_window]]
    sac.train(sum(limits[:-1]) + 1, "cpu", tmp_path, curriculum=True, long_transport=long_transport, batch_size=512)
    config = json.loads((tmp_path / "sac.json").read_text())
    assert config["rollout_max_steps"] == final_window[1]
    with (tmp_path / "progress.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [int(row["episode_limit"]) for row in rows] == limits
    assert [int(row["curriculum_stage"]) for row in rows] == [1, 1, 2, 2, 3, 3, 4]
    assert all(row["step"] == row["buffer_size"] for row in rows)
    assert rows[-1]["end_reason"] == "budget"
    history = [json.loads(line) for line in (tmp_path / "curriculum.jsonl").read_text().splitlines()]
    assert [entry["next_stage"] for entry in history] == [1, 2, 2, 3, 3, 4]
    for entry in history[1::2]:
        assert (tmp_path / "checkpoints" / str(entry["step"]) / "model.safetensors").is_file()


def test_critic_soft_returns():
    from walkbaby.critic_warmup import soft_returns

    result = soft_returns(torch.tensor([0., 1., -1.]), torch.tensor([-3., -2., -1.]), 0.1, 1.)
    torch.testing.assert_close(result, torch.tensor([.3, .1, -1.]))


def test_warm_start_frozen_policy_then_joint_training(renderer, monkeypatch, tmp_path):
    from safetensors.torch import load_file

    from walkbaby.critic_warmup import WarmupConfig

    source = tmp_path / "source"
    dest = tmp_path / "dest"
    sac.train(5, "cpu", source, curriculum=True, batch_size=3)
    (source / "curriculum.jsonl").write_text('{"next_stage": 2}\n')
    monkeypatch.setattr(sac, "WarmupConfig", lambda: WarmupConfig(episodes=1, q1_samples=1, new_samples=1, epochs_per_round=2))
    sac.train(52, "cpu", dest, seed=1, curriculum=True, init_from=source, critic_warmup=True, batch_size=4)
    settings = json.loads((dest / "sac.json").read_text())
    assert settings["initial_stage"] == 2 and settings["initial_steps"] == 5
    with (dest / "progress.csv").open() as log:
        row = next(csv.DictReader(log))
    assert row["phase"] == "mc_q1" and row["actor_loss"] == "" and row["critic_loss"]
    assert 25 <= int(row["episode_limit"]) <= 50
    assert float(row["temperature"]) == pytest.approx(settings["temperature_init"])
    before = load_file(source / "model.safetensors")
    after = load_file(dest / "model.safetensors")
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    initial_q = load_file(dest / "checkpoints/0/critic.safetensors")
    trained_q = load_file(dest / "critic.safetensors")
    assert any(not torch.equal(initial_q[k], trained_q[k]) for k in initial_q if k.startswith("critic_ensemble.critics.0"))
    assert all(torch.equal(initial_q[k], trained_q[k]) for k in initial_q if not k.startswith("critic_ensemble.critics.0"))
    assert not (dest / "curriculum.jsonl").exists()
    assert len((dest / "critic_validation.jsonl").read_text().splitlines()) == 3

    # 模拟验证通过，检查只在完整回合结束后切换，后续真实 SAC 更新能改变策略。
    check = sac.CriticWarmup.check

    def approve(self, step):
        check(self, step)
        self.ready = self.epochs > 0

    monkeypatch.setattr(sac.CriticWarmup, "check", approve)
    out = tmp_path / "joint"
    sac.train(15, "cpu", out, max_steps=6, batch_size=3, init_from=source, critic_warmup=True)
    with (out / "progress.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [r["phase"] for r in rows] == ["mc_q1", "mc_twin", "joint"]
    assert rows[2]["actor_loss"] and rows[2]["buffer_size"] == "15"
    for step in [6, 12]:
        checkpoint = out / "checkpoints" / str(step)
        actor = load_file(checkpoint / "model.safetensors")
        assert all(torch.equal(actor[k], before[k]) for k in before)
        q = load_file(checkpoint / "critic.safetensors")
        keys = [k for k in q if k.startswith("critic_ensemble.critics.")]
        assert keys and all(torch.equal(q[k], q[k.replace("ensemble", "target")]) for k in keys)
        assert all(torch.equal(q[k], q[k.replace("critics.0.", "critics.1.")]) for k in keys) == (step == 6)
    joint = load_file(out / "model.safetensors")
    assert any(not torch.equal(joint[k], before[k]) for k in before if k.startswith("actor.head"))
    assert any(not torch.equal(joint[k], before[k]) for k in before if k.startswith("actor.encoder"))


def test_validation_requires_both_critics_and_resets_streak(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from walkbaby import critic_warmup as warm

    model = torch.nn.Linear(1, 1)
    critics = torch.nn.ModuleList([torch.nn.Linear(1, 1, bias=False) for _ in range(2)])
    algorithm = SimpleNamespace(policy=model, log_alpha=torch.nn.Parameter(torch.zeros(1)),
                                critic_ensemble=SimpleNamespace(critics=critics, state_dict=dict),
                                critic_target=SimpleNamespace(load_state_dict=lambda state: None),
                                config=SimpleNamespace(critic_lr=.0003))
    monkeypatch.setattr(warm, "validation_data", lambda *args: (torch.ones(3, 1), torch.ones(3)))
    for head in critics:
        head.weight.detach().fill_(0.8)
    gate = warm.CriticWarmup(algorithm, tmp_path, 25, 50,
                             warm.WarmupConfig(min_epochs=2))
    with pytest.raises(RuntimeError):
        gate.advance(0)
    for i in (1, 2, 3):
        gate.epochs = i
        gate.check(i)
        assert gate.ready is (i == 3)
    assert not gate.advance(3) and not gate.ready and gate.streak == 0
    assert not model.weight.requires_grad
    for i, value in enumerate([0.8, 0.8, 0.6, 0.6, 0.6], start=1):
        critics[1].weight.detach().fill_(value)
        gate.epochs = i
        gate.check(i)
        assert gate.ready is (i == 5)
    assert gate.advance(5)
    assert all(p.requires_grad for p in model.parameters()) and algorithm.log_alpha.requires_grad


def test_mc_labels_use_sampled_actions_and_end_at_episode_boundary(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from walkbaby import critic_warmup as warm

    class FixedPolicy(torch.nn.Module):
        def actor(self, state):
            return state[:, :1], state[:, 1], None

    algorithm = SimpleNamespace(policy=FixedPolicy(), temperature=0.1, log_alpha=torch.nn.Parameter(torch.zeros(1)),
                                critic_ensemble=SimpleNamespace(encoder=torch.nn.Identity(), critics=torch.nn.ModuleList(
                                    [torch.nn.Linear(3, 1) for _ in range(2)])),
                                config=SimpleNamespace(critic_lr=.0003, discount=1.0))
    monkeypatch.setattr(warm, "validation_data", lambda *args: (torch.ones(3, 3), torch.ones(3)))
    warmup = warm.CriticWarmup(algorithm, tmp_path, 25, 50, warm.WarmupConfig())
    for action, log_prob in [(0.1, -1.), (0.2, -2.), (0.3, -3.)]:
        warmup.act(torch.tensor([[action, log_prob]]))
    assert warmup.finish_episode([0., 1., -1.], 3, 64) is None
    warmup.act(torch.tensor([[0.4, -4.]]))
    warmup.finish_episode([2.], 4, 64)
    torch.testing.assert_close(warmup.labels, torch.tensor([.5, .3, -1., 2.]))
    torch.testing.assert_close(warmup.inputs[:, -1], torch.tensor([.1, .2, .3, .4]))


def test_restart_at_verified_q1_copy(renderer, monkeypatch, tmp_path):
    from safetensors.torch import load_file

    from walkbaby.critic_warmup import WarmupConfig

    source, first, new = (tmp_path / k for k in ("source", "first", "new"))
    sac.train(1, "cpu", source, max_steps=4)
    monkeypatch.setattr(sac, "WarmupConfig", lambda: WarmupConfig(episodes=1, q1_samples=4, new_samples=4, epochs_per_round=1))
    check = sac.CriticWarmup.check

    def approve(self, step):
        check(self, step)
        if self.phase == "mc_q1" and self.epochs:
            self.ready = True
            with self.history.open("a") as f:
                f.write(json.dumps(dict(step=step, phase="mc_q1", ready=True)) + "\n")

    monkeypatch.setattr(sac.CriticWarmup, "check", approve)
    sac.train(4, "cpu", first, max_steps=4, init_from=source, critic_warmup=True)
    ck = first / "checkpoints/4"
    with pytest.raises(ValueError, match="没有通过"):
        sac.train(1, "cpu", tmp_path / "wrong", init_from=source, critic_warmup=True, q1_checkpoint=first / "checkpoints/0")
    sizes = []
    fit = sac.CriticWarmup.fit_epoch

    def record(self, batch_size):
        sizes.append(len(self.labels))
        return fit(self, batch_size)

    monkeypatch.setattr(sac.CriticWarmup, "fit_epoch", record)
    sac.train(10, "cpu", new, max_steps=4, seed=2, init_from=source, critic_warmup=True, q1_checkpoint=ck)
    assert sizes == [4, 4]
    assert json.loads((new / "sac.json").read_text())["initial_steps"] == 5
    saved = load_file(ck / "critic.safetensors")
    loaded = load_file(new / "checkpoints/0/critic.safetensors")
    assert all(torch.equal(v, loaded[k]) for k, v in saved.items())
