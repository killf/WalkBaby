"""通过它注册的 Gymnasium API 来跑拾取立方体的场景。

python scripts/02_gym_env.py
"""

import gymnasium as gym

from walkbaby.tasks import pick_cube

# 场景在导入时就注册了自己的 gym id。
env = gym.make(pick_cube.GYM_ID)

observation, info = env.reset(seed=42)
for _ in range(1000):
    # 策略的动作就放在这里。
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)
    print(f"reward {reward:+.3f}  {info['rewards']}")

    # 回合结束就复位，开始下一回合。
    if terminated or truncated:
        observation, info = env.reset()

env.close()
