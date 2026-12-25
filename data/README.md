# PickCube 示范数据

`pretrain/<seed>.npz` 每个文件保存一条 MuJoCo 判定投放成功的轨迹。生成时只通过 `env.step()` 控制仿真，逆运动学使用独立的状态求解。脚本先让机械臂观察工作台，确认目标中心可见，再使用仿真坐标规划抓取与投放。为加速渲染，示范图像关闭了阴影。

| 字段 | 内容 |
|---|---|
| `seed` | 重建场景的随机种子 |
| `target` | 目标名称，例如 `red_cube`。训练时转换为 RGB 向量 |
| `image` | 腕部 RGB 图像，形状为 `(N, 96, 128, 3)`，像素为 uint8 |
| `state` | 形状为 `(N, 12)`，前 6 维是关节角度，后 6 维是关节速度 |
| `action` | 形状为 `(T, 6)`，每行是归一化到 [-1, 1] 的关节目标位置 |
| `score` | 环境结束时的累计奖励 |

控制频率为 25 Hz，观测频率为 5 Hz。第 i 帧对应执行 `action[5*i:5*i+5]` 之前的画面和关节状态。文件保留末尾不满 5 步的动作，预训练只使用完整动作组。

```python
import numpy as np

with np.load("data/pretrain/10000.npz") as demo:
    rgb = demo["image"][6]
    state = demo["state"][6]
    actions = demo["action"][30:35]
```

## 生成与训练

从项目根目录运行。生成命令会从已有数据继续，直至达到指定条数。预训练按完整轨迹留出 5% 验证，名单保存在模型目录下的 `validation.txt`。

```bash
MUJOCO_GL=egl LP_NUM_THREADS=1 uv run python scripts/05_demonstrations.py --count 1000
uv run --extra cuda --extra lerobot python -m walkbaby.pretrain --device cuda
MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train --pretrained logs/pretrained --out logs/sac_bc
```

预训练只使用图像、关节状态和目标颜色预测动作。加载预训练策略后，SAC 的价值网络和优化器从头初始化。
