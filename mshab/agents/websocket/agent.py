"""
WebSocket Policy Agent: 外部接口每次输入一帧、输出一帧 action；
内部按 1, 4, 4, 4 规律与 wan_va_server 通信。
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# 添加项目根目录以导入 websocket_client_policy
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy


# mshab pixels key -> server obs_cam_keys
DEFAULT_PIXEL_MAPPING = {
    "observation.images.top": "fetch_head_rgb",
    "observation.images.wrist": "fetch_hand_rgb",
}


def _pixels_to_frame(pixels: dict, pixel_mapping: dict) -> dict:
    """将 mshab pixels 转为 server 期望的 frame 格式。"""
    frame = {}
    for server_key, mshab_key in pixel_mapping.items():
        if mshab_key not in pixels:
            continue
        img = pixels[mshab_key]
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()
        if img.ndim == 5:
            img = img[0, -1]  # (B,fs,C,H,W) -> (C,H,W)，取最后一帧
        elif img.ndim == 4:
            img = img[0]  # (1,C,H,W) -> (C,H,W)
        if img.ndim == 3:
            # (C,H,W) -> (H,W,C), 若 C==1 则重复为 3 通道
            img = np.transpose(img, (1, 2, 0))
            img = img[:, :, ::-1] # BGR -> RGB
            if img.shape[-1] == 1:
                img = np.repeat(img, 3, axis=-1)
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
        frame[server_key] = img
    return frame

def preprocess_action(action: np.ndarray) -> np.ndarray:
    """将 action 转为 server 期望的格式。action 形状为 (11, 1, 4)，输出 (13, 1, 4)。"""
    action = np.asarray(action)
    action_out = np.zeros((13, 1, 4), dtype=action.dtype)
    action_out[:7] = action[:7]                  # arm 7-dim
    action_out[7] = action[10]                   # gripper (original last index)
    action_out[8:10] = 0                         # reserved 0s
    action_out[10:13] = action[7:10]            # base action
    return action_out



class Agent(nn.Module):
    """
    外部接口：每次 forward(obs) 输入一帧观测，输出一帧 action。
    内部按 1, 4, 4, 4 规律：首帧单帧 infer，之后每 4 帧做 compute_kv_cache + infer。
    """

    FRAME_CHUNK_SIZE = 4
    KEY_FRAMES_PER_CHUNK = 4 * FRAME_CHUNK_SIZE  # 4*frame_chunk_size

    def __init__(
        self,
        url: str,
        single_act_shape,
        prompt: str = "",
        host: str = "localhost",
        port: int = 29060,
        pixel_mapping: dict = None,
    ):
        super().__init__()
        self.single_act_shape = single_act_shape
        self.prompt = prompt or ""
        self.pixel_mapping = pixel_mapping or DEFAULT_PIXEL_MAPPING

        # 解析 url：支持 "ws://host:port" 或 "host:port" 或仅 port
        url_str = str(url)
        if url_str.startswith("ws://"):
            parts = url_str.replace("ws://", "").split(":")
            _host = parts[0] or host
            _port = int(parts[-1]) if len(parts) > 1 else port
        elif ":" in url_str:
            _host, _port = url_str.split(":")[0], int(url_str.split(":")[-1])
        else:
            _host = host
            _port = int(url_str) if url_str.isdigit() else port
        self._policy = WebsocketClientPolicy(host=_host, port=_port)

        self._frame_count = 0
        self._frame_buffer = []
        self._action_buffer = []
        self._last_action = None
        self._last_action_chunk = None  # 用于 compute_kv_cache 的 state

    def reset(self, prompt: str = None):
        """重置 agent，开始新 episode。"""
        if prompt is not None:
            self.prompt = prompt
        self._policy.infer({"reset": True, "prompt": self.prompt})
        self._frame_count = 0
        self._frame_buffer = []
        self._action_buffer = []
        self._last_action = None
        self._last_action_chunk = None

    def _obs_to_frame(self, observations: dict) -> dict:
        """将 mshab observations 转为 server 的 frame dict。"""
        pixels = observations.get("pixels", {})
        state = observations.get("state")
        frame = _pixels_to_frame(pixels, self.pixel_mapping)
        state_np = (
            state.detach().cpu().numpy().astype(np.float32).ravel()
            if torch.is_tensor(state)
            else np.asarray(state, dtype=np.float32).ravel()
        )
        frame["observation.state"] = state_np
        frame["task"] = self.prompt
        return frame

    def _get_single_action_from_chunk(self, action_chunk: np.ndarray, step: int) -> np.ndarray:
        """从 action chunk (C, F, H) 中取第 step 个 action。"""
        # action_chunk: (C_used, frame_chunk_size, action_per_frame)
        C, F, H = action_chunk.shape
        total_steps = F * H
        step = step % total_steps
        f, h = step // H, step % H
        act = action_chunk[:, f, h].ravel()
        # 若 single_act_shape 需要更多维度，用零填充
        n_need = int(np.prod(self.single_act_shape))
        if len(act) < n_need:
            act = np.pad(act, (0, n_need - len(act)), mode="constant", constant_values=0)
        elif len(act) > n_need:
            act = act[:n_need]
        return act

    def forward(self, observations) -> torch.Tensor:
        device = observations["state"].device
        frame = self._obs_to_frame(observations)

        # 首帧：单帧 infer
        if self._frame_count == 0:
            result = self._policy.infer(dict(
                obs=frame,
                prompt=self.prompt,
                save_visualization=False,
                video_guidance_scale=5.0,
                action_guidance_scale=5.0,
            ))
            action_chunk = result.get("action")
            if action_chunk is None:
                raise RuntimeError("Server returned no action")
            action_chunk = np.asarray(action_chunk)
            action_chunk = preprocess_action(action_chunk) # 11-dim -> 13-dim
            self._last_action_chunk = action_chunk
            # 展开为逐 step 的 action
            C, F, H = action_chunk.shape
            for step in range(F * H):
                self._action_buffer.append(self._get_single_action_from_chunk(action_chunk, step))
            self._frame_count = 1
            act = self._action_buffer.pop(0)
            self._last_action = act
            return torch.tensor(act, dtype=torch.float32, device=device)

        # 后续帧：先尝试从 buffer 取
        self._frame_buffer.append(frame)
        if self._action_buffer:
            act = self._action_buffer.pop(0)
            self._last_action = act
            return torch.tensor(act, dtype=torch.float32, device=device)

        # buffer 耗尽：需要 compute_kv_cache + infer
        if len(self._frame_buffer) >= self.KEY_FRAMES_PER_CHUNK:
            key_frame_list = self._frame_buffer[: self.KEY_FRAMES_PER_CHUNK]
            self._frame_buffer = self._frame_buffer[self.KEY_FRAMES_PER_CHUNK :]

            self._policy.infer(dict(
                obs=key_frame_list,
                compute_kv_cache=True,
                imagine=False,
                save_visualization=False,
                state=self._last_action_chunk,
            ))
            result = self._policy.infer(dict(
                obs=key_frame_list[0],  # infer 用 first_obs 即可（KV 已缓存）
                prompt=self.prompt,
                save_visualization=False,
                video_guidance_scale=5.0,
                action_guidance_scale=5.0,
            ))
            action_chunk = result.get("action")
            if action_chunk is not None:
                action_chunk = np.asarray(action_chunk)
                action_chunk = preprocess_action(action_chunk) # 11-dim -> 13-dim
                self._last_action_chunk = action_chunk
                C, F, H = action_chunk.shape
                for step in range(F * H):
                    self._action_buffer.append(self._get_single_action_from_chunk(action_chunk, step))

        if self._action_buffer:
            act = self._action_buffer.pop(0)
            self._last_action = act
            return torch.tensor(act, dtype=torch.float32, device=device)
        # 无新 action 时重复上一帧
        if self._last_action is not None:
            return torch.tensor(self._last_action, dtype=torch.float32, device=device)
        raise RuntimeError("No action available")
