from walkbaby.curriculum import STAGES
from walkbaby.curriculum import Curriculum


def record(schedule, progress, *, seen=True, replay=False, reason="timeout"):
    return schedule.record(end_reason=reason, seen=seen, replay=replay, end_progress=progress,
                           peak_progress=max(progress, int(seen)), lifted=progress >= 4)


def block(schedule, values):
    assert len(values) == 100
    for value in values[:-1]:
        assert record(schedule, value, seen=value >= 0) is None
    return record(schedule, values[-1], seen=values[-1] >= 0)


def test_curriculum_requires_consecutive_blocks_and_fresh_scenes():
    schedule = Curriculum()
    assert [(s.min_steps, s.max_steps) for s in STAGES] == [(13, 25), (25, 50), (25, 75), (25, 125)]
    for _ in range(200):
        assert record(schedule, 7, replay=True) is None
        assert record(schedule, 7, reason="budget") is None
    assert not schedule.counts
    # 碰倒桶前看到目标不算达标，失败回合仍计入分母。
    for _ in range(100):
        report = record(schedule, 0, reason="trash_tipped")
    assert not report["passed"] and report["counts"]["seen"] == 0
    passing = [1] * 15 + [0] * 35 + [-1] * 50
    assert block(schedule, passing)["streak"] == 1
    assert not block(schedule, [1] * 14 + [0] * 86)["passed"]
    assert block(schedule, passing)["next_stage"] == 1
    assert block(schedule, passing)["next_stage"] == 2
    assert schedule.streak == 0 and not schedule.counts
    assert not block(schedule, [1] * 100)["passed"]
    for stage in (2, 3):
        assert block(schedule, [2] * 5 + [1] * 20 + [0] * 75)["next_stage"] == stage
    assert not block(schedule, [3] * 100)["passed"]
    for stage in (3, 4):
        assert block(schedule, [4] + [3] * 4 + [0] * 95)["next_stage"] == stage
    for _ in range(3):
        assert block(schedule, [7] * 100)["next_stage"] == 4
