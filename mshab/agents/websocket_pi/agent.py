"""
OpenPI WebSocket agent: 与 ``scripts/serve_policy.py`` 启动的 ``WebsocketPolicyServer``
（见 ``openpi.serving.websocket_policy_server``）通信，把观测发给远端
``openpi.policies.policy.Policy.infer`` 做推理，取回 ``actions`` 并在本环境执行。

协议与 ``openpi_client.websocket_client_policy.WebsocketClientPolicy`` 一致：
连接后首包为 policy metadata（msgpack），之后每帧 client send(obs)、server send(infer 结果)。
"""

from collections import deque
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from openpi_client.websocket_client_policy import WebsocketClientPolicy

# 默认把 mshab Fetch 的 RGB 映射到 Libero 风格键（与 ``libero_policy.LiberoInputs`` 读取的键一致）
DEFAULT_PIXEL_MAPPING: Dict[str, str] = {
    "observation/image": "fetch_head_rgb",
    "observation/wrist_image": "fetch_hand_rgb",
}


def _preprocess_action_11_to_13(action: np.ndarray) -> np.ndarray:
    """与 mshab 其他 websocket / debug agent 一致：11 维 policy 输出 -> 13 维环境 action。"""
    action = np.asarray(action)
    out = np.zeros(13, dtype=action.dtype)
    out[:8] = action[:8]
    out[8:10] = 0
    out[10:13] = action[10:13]
    return out


def _to_uint8_hwc(img: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """(C,H,W) 或 (H,W,C) 或 float [0,1] -> uint8 (H,W,C) RGB。"""
    if torch.is_tensor(img):
        img = img.detach().cpu().numpy()
    img = np.asarray(img)
    if img.ndim == 5:
        img = img[0, -1]
    elif img.ndim == 4:
        img = img[0]
    if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0:
            img = (img * 255.0).clip(0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    # bgr to rgb
    # img = img[..., ::-1]
    return img


def _slice_tree(obs: Dict[str, Any], batch_index: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in obs.items():
        if isinstance(v, dict):
            out[k] = _slice_tree(v, batch_index)
        elif torch.is_tensor(v):
            out[k] = v[batch_index]
        elif isinstance(v, np.ndarray):
            out[k] = v[batch_index]
        else:
            out[k] = v
    return out


def _to_numpy(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class Agent(nn.Module):
    """
    通过 WebSocket 调用 OpenPI server，对 batch 中每个环境依次 ``infer``，
    返回 ``(B, *single_act_shape)`` 的 tensor，供 ``mshab.evaluate`` 等逻辑使用。

    默认观测格式与 ``serve_policy`` 上加载的 Libero 类 checkpoint（``LiberoInputs``）一致：
    ``observation/state``, ``observation/image``, ``observation/wrist_image``, ``prompt``。
    若你使用 ALOHA / DROID 等 config，请通过 ``pixel_mapping`` / 自定义 ``extra_obs_keys`` 对齐训练时的原始键。
    """

    def __init__(
        self,
        url: str,
        single_act_shape: Tuple[int, ...],
        prompt: str = "",
        host: str = "localhost",
        port: int = 8000,
        *,
        api_key: Optional[str] = None,
        action_time_index: int = 0,
        action_buffer_size: Optional[int] = 1,
        coerce_11_to_13: bool = True,
        extra_obs_keys: Optional[Dict[str, Any]] = None,
        record_inference_trace: bool = False,
    ):
        super().__init__()
        if action_buffer_size is not None and action_buffer_size < 1:
            raise ValueError("action_buffer_size must be >= 1, or None to use the full predicted horizon")
        self.single_act_shape = single_act_shape
        self.prompt = prompt or ""
        self.pixel_mapping = dict(DEFAULT_PIXEL_MAPPING)
        self.action_time_index = action_time_index
        self.action_buffer_size = action_buffer_size
        self.coerce_11_to_13 = coerce_11_to_13
        self.extra_obs_keys = extra_obs_keys or {}
        self.record_inference_trace = record_inference_trace
        self._action_buffers: List[deque[np.ndarray]] = []
        self._latest_inference_records: List[Dict[str, Any]] = []

        ws_host, ws_port = _parse_ws_host_port(url, host, port)
        self._policy = WebsocketClientPolicy(host=ws_host, port=ws_port)
        self._server_metadata = self._policy.get_server_metadata()

    @property
    def server_metadata(self) -> Dict[str, Any]:
        return self._server_metadata

    def reset(self, prompt: Optional[str] = None) -> None:
        """新 episode 时更新语言指令（OpenPI policy 本身无 client 端状态）。"""
        if prompt is not None:
            self.prompt = prompt
        self._policy.reset()
        self._action_buffers = []
        self._latest_inference_records = []

    def pop_latest_inference_records(self) -> List[Dict[str, Any]]:
        records = self._latest_inference_records
        self._latest_inference_records = []
        return records

    def _single_obs_to_openpi(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        pixels = observations.get("pixels", {})
        state = observations["state"]
        state_np = (
            state.detach().cpu().numpy().astype(np.float32).ravel()
            if torch.is_tensor(state)
            else np.asarray(state, dtype=np.float32).ravel()
        )

        obs: Dict[str, Any] = {
            "observation/state": state_np,
            "prompt": self.prompt,
        }
        for openpi_key, mshab_key in self.pixel_mapping.items():
            if mshab_key not in pixels:
                continue
            obs[openpi_key] = _to_uint8_hwc(pixels[mshab_key])
        obs.update(self.extra_obs_keys)
        return obs

    def _vectorize_action(self, actions: np.ndarray) -> np.ndarray:
        """``Policy.infer`` 经 ``LiberoOutputs`` 后一般为 ``(horizon, dim)``，取一时间步并 pad 到环境维度。"""
        actions = np.asarray(actions)
        if actions.ndim >= 2:
            t = min(self.action_time_index, actions.shape[0] - 1)
            act = actions[t].ravel()
        else:
            act = actions.ravel()
        if self.coerce_11_to_13 and act.size == 11:
            act = _preprocess_action_11_to_13(act)
        return act

    def _vectorize_action_sequence(self, actions: np.ndarray) -> List[np.ndarray]:
        """把 server 返回的 action horizon 展开为最多 ``action_buffer_size`` 个逐步执行的 action。"""
        actions = np.asarray(actions)
        if actions.ndim >= 2:
            start = min(self.action_time_index, actions.shape[0] - 1)
            stop = actions.shape[0] if self.action_buffer_size is None else min(
                start + self.action_buffer_size,
                actions.shape[0],
            )
            return [self._vectorize_action(action) for action in actions[start:stop]]
        return [self._vectorize_action(actions)]

    def _ensure_action_buffers(self, batch_size: int) -> None:
        if len(self._action_buffers) != batch_size:
            self._action_buffers = [deque() for _ in range(batch_size)]

    def forward(self, observations: Dict[str, Any]) -> torch.Tensor:
        self._latest_inference_records = []
        observations["state"] = observations["agent"]["qpos"]
        device = observations["state"].device
        b = int(observations["state"].shape[0])
        self._ensure_action_buffers(b)
        rows: List[np.ndarray] = []
        for i in range(b):
            if self._action_buffers[i]:
                rows.append(self._action_buffers[i].popleft())
                continue

            sub = _slice_tree(observations, i)
            packed = self._policy.infer(self._single_obs_to_openpi(sub))
            if isinstance(packed, dict) and "actions" in packed:
                actions = packed["actions"]
            else:
                raise RuntimeError(f"Unexpected server response keys: {packed.keys() if isinstance(packed, dict) else type(packed)}")
            action_sequence = self._vectorize_action_sequence(actions)
            if not action_sequence:
                raise RuntimeError("Server returned an empty action sequence")
            if self.record_inference_trace:
                pred_actions = np.asarray(actions)
                start = min(self.action_time_index, pred_actions.shape[0] - 1) if pred_actions.ndim >= 2 else 0
                stop = pred_actions.shape[0] if self.action_buffer_size is None else min(
                    start + self.action_buffer_size,
                    pred_actions.shape[0],
                )
                record: Dict[str, Any] = {
                    "local_index": i,
                    "state": _to_numpy(sub["state"]).copy(),
                    "pred_actions": pred_actions[start:stop].copy() if pred_actions.ndim >= 2 else pred_actions.copy(),
                }
                if packed.get("traj") is not None:
                    pred_traj = np.asarray(packed["traj"])
                    record["pred_traj"] = pred_traj[start:stop].copy() if pred_traj.ndim >= 2 else pred_traj.copy()
                if "policy_timing" in packed:
                    record["policy_timing"] = packed["policy_timing"]
                if "server_timing" in packed:
                    record["server_timing"] = packed["server_timing"]
                self._latest_inference_records.append(record)
            rows.append(action_sequence[0])
            self._action_buffers[i].extend(action_sequence[1:])
        return torch.as_tensor(np.stack(rows, axis=0), dtype=torch.float32, device=device)


def _parse_ws_host_port(url: str, host: str, port: int) -> Tuple[str, Optional[int]]:
    """解析 ``url`` / ``host`` / ``port``，生成 ``WebsocketClientPolicy`` 所需的 ``(host, port)``。"""
    url_str = str(url).strip()
    if url_str.startswith("ws://") or url_str.startswith("wss://"):
        return url_str, None
    if ":" in url_str:
        parts = url_str.split(":")
        h, p = parts[0], int(parts[-1])
        return h, p
    if url_str.isdigit():
        return host, int(url_str)
    return host, port
