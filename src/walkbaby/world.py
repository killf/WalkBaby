"""与奖励、颜色指令和 SAC 解耦的视觉编码器与动作条件世界模型。"""
import torch
from torch import nn

VISUAL = "observation.visual_features"
JOINT = "observation.joint_features"
MEMORY = "observation.world_memory"
CHANNELS = 16
FEATURE_SHAPE = (CHANNELS, 12, 16)
FEATURE_SIZE = CHANNELS * 12 * 16
MEMORY_SIZE = 256
JOINT_SIZE = 64
ACTION_SIZE = 32


def joint_features(joints):
    # 将角速度缩放到与关节位置相近的数量级，原始观测仍保留物理单位。
    return torch.cat((joints[..., :6], joints[..., 6:] / 10), dim=-1)


class VisualEncoder(nn.Sequential):
    """[0,1] RGB 96×128 → 16×12×16，保留位置供 ACT 做注意力。"""

    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 48, 4, 2, 1), nn.GroupNorm(4, 48), nn.SiLU(),
            nn.Conv2d(48, CHANNELS, 4, 2, 1), nn.GroupNorm(1, CHANNELS), nn.Tanh(),
        )


class JointEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, JOINT_SIZE), nn.LayerNorm(JOINT_SIZE))

    def forward(self, joints):
        return super().forward(joint_features(joints))


class ActionEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, ACTION_SIZE), nn.LayerNorm(ACTION_SIZE))


def _unpack_gru_weights(module, state_dict, prefix, local_metadata):
    # cuDNN 会把 GRU 参数拼进同一块存储。仅为存档复制切片，保留训练时的布局。
    for name, _ in module.named_parameters(recurse=False):
        key = prefix + name
        tensor = state_dict[key]
        if tensor.nbytes != tensor.untyped_storage().nbytes():
            state_dict[key] = tensor.clone()


class WorldModel(nn.Module):
    """h[t] 只读到 t 的观测与 t-1 的动作。预测头另读 a[t]。"""

    def __init__(self, joint_size=JOINT_SIZE, action_size=ACTION_SIZE):
        super().__init__()
        self.action_size = action_size
        inputs = MEMORY_SIZE + joint_size + action_size
        self.visual = nn.Sequential(nn.Linear(FEATURE_SIZE, MEMORY_SIZE), nn.LayerNorm(MEMORY_SIZE), nn.SiLU())
        self.history = nn.GRU(inputs, MEMORY_SIZE, batch_first=True)
        self.history.register_state_dict_post_hook(_unpack_gru_weights)
        self.transition = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU())
        self.context = nn.Linear(128, 8)
        self.visual_delta = nn.Sequential(
            nn.Conv2d(CHANNELS + 8, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, CHANNELS, 3, padding=1),
        )
        self.joint_delta = nn.Linear(128, joint_size)

    def observe(self, visual, joints, previous_actions, memory=None):
        """批量序列 [B,T,...]，每条序列从一局开头开始，或显式传入上一步记忆。"""
        x = torch.cat((self.visual(visual.flatten(2)), joints, previous_actions), dim=-1)
        states, _ = self.history(x, None if memory is None else memory.unsqueeze(0))
        return states

    def predict(self, memory, action, visual, joints):
        """输入均为隐向量，输出下一步视觉和关节隐状态。"""
        x = self.transition(torch.cat((memory, joints, action), dim=-1))
        context = self.context(x)[:, :, None, None].expand(-1, -1, *visual.shape[-2:])
        change = self.visual_delta(torch.cat((visual, context), dim=1))
        return visual + change, joints + self.joint_delta(x)


class Perception(nn.Module):
    def __init__(self, *, latent_inputs=True):
        super().__init__()
        self.vision = VisualEncoder()
        if latent_inputs:
            self.joint = JointEncoder()
            self.action = ActionEncoder()
            self.world = WorldModel()
        else:
            # 兼容第一版世界模型存档，其动力学读入缩放后的关节值和原始动作。
            self.joint = None
            self.action = nn.Identity()
            self.world = WorldModel(12, 6)

    @torch.no_grad()
    def step(self, image, joints, previous_memory=None, previous_action=None):
        if (previous_memory is None) != (previous_action is None):
            raise ValueError("上一时刻的动作和记忆必须一起提供")
        previous = (joints.new_zeros(len(joints), self.world.action_size) if previous_action is None
                    else self.action(previous_action))
        visual = self.vision(image)
        encoded = self.joint(joints) if self.joint is not None else joint_features(joints)
        memory = self.world.observe(visual[:, None], encoded[:, None], previous[:, None], previous_memory)
        return visual, encoded, memory[:, 0]
