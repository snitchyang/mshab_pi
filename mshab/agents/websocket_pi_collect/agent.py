"""
WebSocket OpenPI data-collection agent.

基于 ``mshab.agents.websocket_pi.agent.Agent``，在执行远端 OpenPI policy 的同时，
逐帧记录 RGB / 深度 / action / 末端执行器相对 base 位姿，并可导出为扁平 HDF5。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import torch

from mshab.agents.websocket_pi.agent import (
    Agent as WebsocketPiAgent,
    _slice_tree,
    _to_numpy,
    _to_uint8_hwc,
)


def _to_depth_hw(depth: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """(S,C,H,W)/(C,H,W)/(H,W,1)/(H,W) -> float32 (H,W)."""
    if torch.is_tensor(depth):
        depth = depth.detach().cpu().numpy()
    depth = np.asarray(depth)

    if depth.ndim == 5:
        depth = depth[0, -1]
    elif depth.ndim == 4:
        depth = depth[-1]

    if depth.ndim == 3:
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"Unexpected depth shape {depth.shape}, expected 2-D depth map.")
    return depth.astype(np.float32, copy=False)


class Agent(WebsocketPiAgent):
    """Websocket PI policy + per-frame dataset collection."""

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
        collect_rgb_key: str = "fetch_head_rgb",
        collect_depth_key: str = "fetch_head_depth",
        action_noise_std: float = 0.0,
        action_noise_clip: Optional[float] = None,
    ):
        super().__init__(
            url=url,
            single_act_shape=single_act_shape,
            prompt=prompt,
            host=host,
            port=port,
            api_key=api_key,
            action_time_index=action_time_index,
            action_buffer_size=action_buffer_size,
            coerce_11_to_13=coerce_11_to_13,
            extra_obs_keys=extra_obs_keys,
            record_inference_trace=record_inference_trace,
        )
        self.collect_rgb_key = collect_rgb_key
        self.collect_depth_key = collect_depth_key
        self.action_noise_std = float(action_noise_std)
        self.action_noise_clip = action_noise_clip

        self._episode_idx_by_env: Optional[np.ndarray] = None
        self._step_idx_by_env: Optional[np.ndarray] = None
        self._next_episode_idx: int = 0

        self._pixels: List[np.ndarray] = []
        self._depth: List[np.ndarray] = []
        self._action: List[np.ndarray] = []
        self._state: List[np.ndarray] = []
        self._proprio: List[np.ndarray] = []
        self._episode_idx: List[int] = []
        self._step_idx: List[int] = []
        self._latest_frame_records: List[Dict[str, Any]] = []

    def _ensure_episode_trackers(self, batch_size: int) -> None:
        if self._episode_idx_by_env is not None and len(self._episode_idx_by_env) == batch_size:
            return
        self._episode_idx_by_env = np.arange(
            self._next_episode_idx,
            self._next_episode_idx + batch_size,
            dtype=np.int64,
        )
        self._next_episode_idx += batch_size
        self._step_idx_by_env = np.zeros(batch_size, dtype=np.int64)

    def mark_episode_done(self, done_mask: Union[np.ndarray, torch.Tensor, List[bool]]) -> None:
        """
        标记哪些 env 已完成 episode，用于正确维护 episode_idx / step_idx。

        建议在 ``env.step`` 后用 ``term | trunc`` 调用。
        """
        if self._episode_idx_by_env is None or self._step_idx_by_env is None:
            return
        done = np.asarray(_to_numpy(done_mask), dtype=bool).ravel()
        if done.size != self._episode_idx_by_env.size:
            raise ValueError(
                f"done_mask length {done.size} != batch size {self._episode_idx_by_env.size}"
            )
        for i, is_done in enumerate(done):
            if not is_done:
                continue
            if i < len(self._action_buffers):
                self._action_buffers[i].clear()
            self._episode_idx_by_env[i] = self._next_episode_idx
            self._next_episode_idx += 1
            self._step_idx_by_env[i] = 0

    def reset(self, prompt: Optional[str] = None) -> None:
        """重置 policy 通信状态，并将当前各 env 进入新的 episode 编号。"""
        super().reset(prompt=prompt)
        if self._episode_idx_by_env is None or self._step_idx_by_env is None:
            return
        batch_size = self._episode_idx_by_env.size
        self._episode_idx_by_env = np.arange(
            self._next_episode_idx,
            self._next_episode_idx + batch_size,
            dtype=np.int64,
        )
        self._next_episode_idx += batch_size
        self._step_idx_by_env = np.zeros(batch_size, dtype=np.int64)

    def pop_latest_frame_records(self) -> List[Dict[str, Any]]:
        records = self._latest_frame_records
        self._latest_frame_records = []
        return records

    def clear_dataset_buffer(self) -> None:
        self._pixels.clear()
        self._depth.clear()
        self._action.clear()
        self._state.clear()
        self._proprio.clear()
        self._episode_idx.clear()
        self._step_idx.clear()
        self._latest_frame_records = []

    def _apply_action_noise(self, actions: torch.Tensor) -> torch.Tensor:
        if self.action_noise_std <= 0:
            return actions
        noise = torch.randn_like(actions) * self.action_noise_std
        if self.action_noise_clip is not None:
            noise = noise.clamp(-self.action_noise_clip, self.action_noise_clip)
        return actions + noise

    def _extract_ee_pose_wrt_base(self, single_obs: Dict[str, Any]) -> np.ndarray:
        extra = single_obs.get("extra", {})
        if isinstance(extra, dict) and "tcp_pose_wrt_base" in extra:
            return np.asarray(_to_numpy(extra["tcp_pose_wrt_base"]), dtype=np.float32).ravel()
        if "tcp_pose_wrt_base" in single_obs:
            return np.asarray(_to_numpy(single_obs["tcp_pose_wrt_base"]), dtype=np.float32).ravel()
        raise KeyError("tcp_pose_wrt_base not found in observation['extra']")

    def _extract_proprio(self, single_obs: Dict[str, Any]) -> np.ndarray:
        agent = single_obs.get("agent", {})
        if isinstance(agent, dict) and "qpos" in agent:
            return np.asarray(_to_numpy(agent["qpos"]), dtype=np.float32).ravel()
        state = single_obs.get("state")
        if state is not None:
            return np.asarray(_to_numpy(state), dtype=np.float32).ravel()
        raise KeyError("Neither observation['agent']['qpos'] nor observation['state'] exists.")

    def forward(self, observations: Dict[str, Any]) -> torch.Tensor:
        raw_actions = super().forward(observations)
        actions = self._apply_action_noise(raw_actions)

        batch_size = int(actions.shape[0])
        self._ensure_episode_trackers(batch_size)
        assert self._episode_idx_by_env is not None
        assert self._step_idx_by_env is not None

        self._latest_frame_records = []
        action_np = actions.detach().cpu().numpy().astype(np.float32)
        for i in range(batch_size):
            single_obs = _slice_tree(observations, i)
            pixels = single_obs.get("pixels", {})
            if self.collect_rgb_key not in pixels:
                raise KeyError(f"Missing RGB key '{self.collect_rgb_key}' in observation['pixels']")
            if self.collect_depth_key not in pixels:
                raise KeyError(f"Missing depth key '{self.collect_depth_key}' in observation['pixels']")

            rgb = _to_uint8_hwc(pixels[self.collect_rgb_key])
            depth = _to_depth_hw(pixels[self.collect_depth_key])
            ee_pose = self._extract_ee_pose_wrt_base(single_obs)
            proprio = self._extract_proprio(single_obs)
            act = action_np[i].reshape(-1).astype(np.float32, copy=False)

            ep_idx = int(self._episode_idx_by_env[i])
            step_idx = int(self._step_idx_by_env[i])

            self._pixels.append(rgb.copy())
            self._depth.append(depth.copy())
            self._action.append(act.copy())
            self._state.append(ee_pose.copy())
            self._proprio.append(proprio.copy())
            self._episode_idx.append(ep_idx)
            self._step_idx.append(step_idx)
            self._latest_frame_records.append(
                {
                    "local_index": i,
                    "episode_idx": ep_idx,
                    "step_idx": step_idx,
                    "action": act.copy(),
                    "ee_pose_wrt_base": ee_pose.copy(),
                }
            )
            self._step_idx_by_env[i] += 1

        return actions

    def export_hdf5(
        self,
        path: Union[str, Path],
        *,
        clear_after_export: bool = False,
        pixel_compression: Optional[str] = None,
        include_depth_dataset: bool = True,
    ) -> Path:
        """
        导出当前缓存为扁平 HDF5。

        必选列对齐 ``pusht-data-schema.md``：``pixels/action/state/proprio/episode_idx/step_idx/ep_len/ep_offset``。
        额外写入：``depth``（可选）与 ``ee_pose_wrt_base``（与 ``state`` 相同）。
        """
        if len(self._action) == 0:
            raise RuntimeError("No collected frames to export.")

        episode_idx = np.asarray(self._episode_idx, dtype=np.int64)
        step_idx = np.asarray(self._step_idx, dtype=np.int64)
        order = np.lexsort((step_idx, episode_idx))

        pixels = np.stack([self._pixels[i] for i in order], axis=0).astype(np.uint8, copy=False)
        depth = np.stack([self._depth[i] for i in order], axis=0).astype(np.float32, copy=False)
        action = np.stack([self._action[i] for i in order], axis=0).astype(np.float32, copy=False)
        state = np.stack([self._state[i] for i in order], axis=0).astype(np.float32, copy=False)
        proprio = np.stack([self._proprio[i] for i in order], axis=0).astype(np.float32, copy=False)
        episode_idx = episode_idx[order]
        step_idx = step_idx[order]

        unique_eps = np.unique(episode_idx)
        remap = {int(ep): idx for idx, ep in enumerate(unique_eps.tolist())}
        mapped_episode_idx = np.asarray([remap[int(ep)] for ep in episode_idx], dtype=np.int64)
        num_eps = len(unique_eps)
        ep_len = np.bincount(mapped_episode_idx, minlength=num_eps).astype(np.int32)
        ep_offset = np.concatenate(
            [np.array([0], dtype=np.int64), np.cumsum(ep_len[:-1], dtype=np.int64)]
        )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out_path, "w") as f:
            f.create_dataset("pixels", data=pixels, compression=pixel_compression)
            if include_depth_dataset:
                f.create_dataset("depth", data=depth, compression=pixel_compression)
            f.create_dataset("action", data=action)
            f.create_dataset("state", data=state)
            f.create_dataset("proprio", data=proprio)
            f.create_dataset("ee_pose_wrt_base", data=state)
            f.create_dataset("episode_idx", data=mapped_episode_idx)
            f.create_dataset("step_idx", data=step_idx.astype(np.int64, copy=False))
            f.create_dataset("ep_len", data=ep_len)
            f.create_dataset("ep_offset", data=ep_offset)

        if clear_after_export:
            self.clear_dataset_buffer()
        return out_path
