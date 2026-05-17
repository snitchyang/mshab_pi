"""
Debug Policy Agent: 从 npy 文件读取预录制的 action 序列，
输入输出接口与其他 agent 一致，使用 action buffer 每次输出一个 action。
npy 文件 shape 为 (11, 40)，11 维转换为 13 维（与 WebSocketPolicyAgent 相同）。
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def preprocess_action_11_to_13(action: np.ndarray) -> np.ndarray:
    """将 11 维 action 转为 13 维，转换方式与 WebSocketPolicyAgent 一致。"""
    action = np.asarray(action)
    action_out = np.zeros(13, dtype=action.dtype)
    action_out[:7] = action[:7]       # arm 7-dim
    action_out[7] = action[10]        # gripper (original last index)
    action_out[8:10] = 0              # reserved 0s
    action_out[10:13] = action[7:10]  # base action
    return action_out


class Agent(nn.Module):
    """
    从 npy 文件读取 action 序列的 debug agent。
    输入接口与其他 agent 一致（observations dict），
    每次 forward 输出一个 action，通过 action buffer 实现。
    npy 文件 shape: (11, 40) -> 11 维 action，40 个 timestep。
    """

    def __init__(self, npy_path: str):
        super().__init__()
        self.npy_path = Path(npy_path)
        print(f"Loading actions from {self.npy_path}")

        # 加载 npy: shape (11, 40)，action 必须是 11 维
        actions_11 = np.load(self.npy_path)
        if actions_11.shape != (11, 40):
            raise ValueError(
                f"Expected npy shape (11, 40), got {actions_11.shape}. "
                f"Action dim must be 11, timesteps 40."
            )

        # 11-dim -> 13-dim，按列（每个 timestep）转换
        self._actions_13 = np.array(
            [preprocess_action_11_to_13(actions_11[:, t]) for t in range(40)],
            dtype=np.float32,
        )  # (40, 13)

        self._action_buffer = []
        self._last_action = None

    def reset(self):
        """重置 agent，开始新 episode，重新从 npy 加载的序列输出。"""
        print("Resetting agent")
        self._action_buffer = list(self._actions_13)
        self._last_action = None

    def forward(self, observations) -> torch.Tensor:
        device = observations["state"].device

        # 首次调用时填充 buffer, 并保存第一帧 rgb 图像
        if not self._action_buffer and self._last_action is None:
            self.reset()

        if self._last_action is None:
            from PIL import Image
            # save first frame rgb image (observations are float32 [0,1], PIL needs uint8 [0,255])
            head_rgb = observations["pixels"]["fetch_head_rgb"].detach().cpu().numpy()[0, 0, :, :, :]
            hand_rgb = observations["pixels"]["fetch_hand_rgb"].detach().cpu().numpy()[0, 0, :, :, :]
            head_rgb = np.transpose(head_rgb, (1, 2, 0))
            hand_rgb = np.transpose(hand_rgb, (1, 2, 0))
            Image.fromarray(np.uint8(head_rgb)).save("observations.images.top.png")
            Image.fromarray(np.uint8(hand_rgb)).save("observations.images.wrist.png")
            print("Saved first frame rgb images to observations.images.top.png and observations.images.wrist.png")

        if self._action_buffer:
            act = self._action_buffer.pop(0)
            self._last_action = act
            return torch.tensor(act, dtype=torch.float32, device=device)

        # buffer 耗尽，重复最后一帧
        if self._last_action is not None:
            return torch.tensor(self._last_action, dtype=torch.float32, device=device)
        raise RuntimeError("No action available")
