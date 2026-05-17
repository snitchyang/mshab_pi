#!/usr/bin/env python
"""Inspect and validate websocket_pi inference traces saved by mshab.evaluate."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation as _R


def _shape_dtype(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"shape={value.shape}, dtype={value.dtype}"
    return f"{type(value).__name__}: {value}"


def _world_tcp_seq_to_chunk_frame(tcp_world_seq: np.ndarray, base_world_0: np.ndarray) -> np.ndarray:
    """Mirror of ``mshab.evaluate._world_tcp_seq_to_chunk_frame``.

    Re-expresses world-frame TCP poses ``(T, 7)`` (SAPIEN ``[x,y,z, qw,qx,qy,qz]``) in the
    chunk's first-frame base, matching the convention of training-time ``MshabTcpBaseToWorldActions``
    so we can validate the transform applied by the evaluator.
    """
    tcp_world_seq = np.asarray(tcp_world_seq, dtype=np.float64)
    base_world_0 = np.asarray(base_world_0, dtype=np.float64).ravel()
    if tcp_world_seq.size == 0:
        return tcp_world_seq.astype(np.float32)
    if tcp_world_seq.ndim == 1:
        tcp_world_seq = tcp_world_seq.reshape(1, -1)

    px, py, pz = float(base_world_0[0]), float(base_world_0[1]), float(base_world_0[2])
    qw, qz = float(base_world_0[3]), float(base_world_0[6])
    theta = 2.0 * np.arctan2(qz, qw)
    c, s = np.cos(theta), np.sin(theta)
    r_base_inv = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p_base = np.array([px, py, pz], dtype=np.float64)

    out = np.empty_like(tcp_world_seq)
    out[:, :3] = (tcp_world_seq[:, :3] - p_base) @ r_base_inv.T
    rot_world = _R.from_quat(tcp_world_seq[:, 3:7])
    rot_chunk = _R.from_euler("z", -theta) * rot_world
    out[:, 3:7] = rot_chunk.as_quat()
    if tcp_world_seq.shape[1] > 7:
        out[:, 7:] = tcp_world_seq[:, 7:]
    return out.astype(np.float32)


def _load_trace(path: Path) -> dict[str, Any]:
    # Traces contain numpy arrays inside Python dict/list objects, so PyTorch 2.6's
    # default weights_only=True cannot load them.
    return torch.load(path, map_location="cpu", weights_only=False)


def _expected_actual_end(record: dict[str, Any], tcp_pose_history: np.ndarray, done_history: np.ndarray) -> int:
    env_idx = int(record["env_idx"])
    step = int(record["step"])
    pred_traj = record.get("pred_traj")
    horizon = len(pred_traj) if pred_traj is not None else len(record["pred_actions"])
    end = min(step + 1 + horizon, len(tcp_pose_history))
    transition_stop = min(step + horizon, len(done_history))
    for transition_step in range(step, transition_stop):
        if done_history[transition_step, env_idx]:
            return min(end, transition_step + 2)
    return end


def _traj_mse(record: dict[str, Any]) -> tuple[float, int, int] | None:
    pred_traj = record.get("pred_traj")
    actual_traj = record.get("actual_traj")
    if not isinstance(pred_traj, np.ndarray) or not isinstance(actual_traj, np.ndarray):
        return None
    if pred_traj.ndim != 2 or actual_traj.ndim != 2:
        return None
    horizon = min(len(pred_traj), len(actual_traj))
    dims = min(pred_traj.shape[-1], actual_traj.shape[-1])
    if horizon == 0 or dims == 0:
        return None
    diff = pred_traj[:horizon, :dims].astype(np.float64) - actual_traj[:horizon, :dims].astype(np.float64)
    return float(np.mean(diff * diff)), horizon, dims


def validate_trace(trace: dict[str, Any], *, require_pred_traj: bool) -> list[str]:
    errors: list[str] = []
    # ``base_pose_history`` is required since ``mshab.evaluate`` started recording the chunk-start
    # base pose for trajectory alignment with ``MshabTcpBaseToWorldActions``.
    required_keys = {
        "records",
        "tcp_pose_history",
        "base_pose_history",
        "done_history",
        "action_buffer_size",
    }
    missing = required_keys - set(trace)
    if missing:
        return [f"missing trace keys: {sorted(missing)}"]

    records = trace["records"]
    tcp_pose_history = trace["tcp_pose_history"]
    base_pose_history = trace["base_pose_history"]
    done_history = trace["done_history"]
    action_buffer_size = int(trace["action_buffer_size"])

    if not isinstance(records, list):
        errors.append("records must be a list")
        return errors
    if not isinstance(tcp_pose_history, np.ndarray) or tcp_pose_history.ndim != 3 or tcp_pose_history.shape[-1] != 7:
        errors.append(f"tcp_pose_history must have shape (T + 1, num_envs, 7), got {_shape_dtype(tcp_pose_history)}")
        return errors
    if (
        not isinstance(base_pose_history, np.ndarray)
        or base_pose_history.ndim != 3
        or base_pose_history.shape[-1] != 7
    ):
        errors.append(f"base_pose_history must have shape (T + 1, num_envs, 7), got {_shape_dtype(base_pose_history)}")
        return errors
    if base_pose_history.shape[:2] != tcp_pose_history.shape[:2]:
        errors.append(
            "base_pose_history must align with tcp_pose_history on (T, num_envs): "
            f"{base_pose_history.shape[:2]} vs {tcp_pose_history.shape[:2]}"
        )
    if not isinstance(done_history, np.ndarray) or done_history.ndim != 2:
        errors.append(f"done_history must have shape (T, num_envs), got {_shape_dtype(done_history)}")
        return errors
    if tcp_pose_history.shape[0] != done_history.shape[0] + 1:
        errors.append(
            "tcp_pose_history length must be done_history length + 1: "
            f"{tcp_pose_history.shape[0]} vs {done_history.shape[0]}"
        )
    if tcp_pose_history.shape[1] != done_history.shape[1]:
        errors.append(
            "tcp_pose_history and done_history must have the same num_envs: "
            f"{tcp_pose_history.shape[1]} vs {done_history.shape[1]}"
        )

    previous_by_env: dict[int, dict[str, Any]] = {}
    record_required = (
        "step",
        "env_idx",
        "state",
        "pred_actions",
        "actual_traj",
        "actual_traj_world",
        "chunk_base_pose_world",
    )
    for idx, record in enumerate(records):
        for key in record_required:
            if key not in record:
                errors.append(f"record {idx}: missing key {key!r}")
                continue
        if any(key not in record for key in record_required):
            continue

        step = int(record["step"])
        env_idx = int(record["env_idx"])
        pred_actions = record["pred_actions"]
        pred_traj = record.get("pred_traj")
        actual_traj = record["actual_traj"]
        actual_traj_world = record["actual_traj_world"]
        chunk_base_pose_world = record["chunk_base_pose_world"]

        if step < 0 or step >= done_history.shape[0]:
            errors.append(f"record {idx}: step {step} outside done_history length {done_history.shape[0]}")
            continue
        if env_idx < 0 or env_idx >= done_history.shape[1]:
            errors.append(f"record {idx}: env_idx {env_idx} outside num_envs {done_history.shape[1]}")
            continue
        if not isinstance(pred_actions, np.ndarray) or pred_actions.ndim < 1:
            errors.append(f"record {idx}: pred_actions must be an ndarray with at least 1 dim")
            continue
        if len(pred_actions) > action_buffer_size:
            errors.append(f"record {idx}: pred_actions horizon {len(pred_actions)} > action_buffer_size {action_buffer_size}")
        if pred_traj is None:
            if require_pred_traj:
                errors.append(f"record {idx}: missing pred_traj")
        else:
            if not isinstance(pred_traj, np.ndarray):
                errors.append(f"record {idx}: pred_traj must be an ndarray when present")
            elif len(pred_traj) != len(pred_actions):
                errors.append(
                    f"record {idx}: pred_traj horizon {len(pred_traj)} != pred_actions horizon {len(pred_actions)}"
                )
        if not isinstance(actual_traj, np.ndarray) or actual_traj.ndim != 2 or actual_traj.shape[-1] != 7:
            errors.append(f"record {idx}: actual_traj must have shape (H, 7), got {_shape_dtype(actual_traj)}")
            continue
        if (
            not isinstance(actual_traj_world, np.ndarray)
            or actual_traj_world.ndim != 2
            or actual_traj_world.shape != actual_traj.shape
        ):
            errors.append(
                f"record {idx}: actual_traj_world must have same shape as actual_traj {actual_traj.shape}, "
                f"got {_shape_dtype(actual_traj_world)}"
            )
            continue
        if (
            not isinstance(chunk_base_pose_world, np.ndarray)
            or chunk_base_pose_world.shape[-1] != 7
        ):
            errors.append(
                f"record {idx}: chunk_base_pose_world must be a 7-D vector, got {_shape_dtype(chunk_base_pose_world)}"
            )
            continue

        expected_start = step + 1
        expected_end = _expected_actual_end(record, tcp_pose_history, done_history)
        expected_world = tcp_pose_history[expected_start:expected_end, env_idx]
        if not np.array_equal(actual_traj_world, expected_world):
            max_abs = (
                float(np.max(np.abs(actual_traj_world - expected_world)))
                if actual_traj_world.shape == expected_world.shape
                else float("nan")
            )
            errors.append(
                f"record {idx}: actual_traj_world does not equal "
                f"tcp_pose_history[{expected_start}:{expected_end}, {env_idx}] "
                f"(actual {actual_traj_world.shape}, expected {expected_world.shape}, max_abs_diff={max_abs})"
            )

        # The base pose stored on the record must be the simulator base at the inference step
        # (chunk frame 0); ``mshab.evaluate`` falls back to the last available step when the
        # history is truncated, so honour the same clamp here.
        base_step = min(step, max(base_pose_history.shape[0] - 1, 0))
        expected_base = base_pose_history[base_step, env_idx]
        if not np.array_equal(chunk_base_pose_world, expected_base):
            max_abs = float(np.max(np.abs(chunk_base_pose_world - expected_base)))
            errors.append(
                f"record {idx}: chunk_base_pose_world does not equal base_pose_history[{base_step}, {env_idx}] "
                f"(max_abs_diff={max_abs})"
            )

        # Re-derive ``actual_traj`` from the world-frame slice + chunk base pose, and verify the
        # evaluator's transform produced the same numbers (small float tolerance).
        if actual_traj_world.size > 0:
            recomputed = _world_tcp_seq_to_chunk_frame(actual_traj_world, chunk_base_pose_world)
            if not np.allclose(recomputed, actual_traj, atol=1e-5, rtol=1e-4):
                max_abs = float(np.max(np.abs(recomputed - actual_traj)))
                errors.append(
                    f"record {idx}: actual_traj does not match the chunk-frame transform of "
                    f"actual_traj_world (max_abs_diff={max_abs})"
                )

        previous = previous_by_env.get(env_idx)
        if previous is not None:
            prev_step = int(previous["step"])
            prev_horizon = len(previous["pred_actions"])
            expected_step = prev_step + prev_horizon
            if step != expected_step and prev_step < done_history.shape[0] and not done_history[prev_step:expected_step, env_idx].any():
                errors.append(
                    f"record {idx}: env {env_idx} step jumps from {prev_step} to {step}; expected {expected_step} "
                    "from previous action buffer horizon"
                )
        previous_by_env[env_idx] = record

    return errors


def print_summary(trace: dict[str, Any], *, max_records: int) -> None:
    records = trace["records"]
    tcp_pose_history = trace["tcp_pose_history"]
    base_pose_history = trace.get("base_pose_history")
    done_history = trace["done_history"]

    print("Trace keys:", sorted(trace.keys()))
    print("action_buffer_size:", trace["action_buffer_size"])
    print("num_records:", len(records))
    print("tcp_pose_history:", _shape_dtype(tcp_pose_history))
    if base_pose_history is not None:
        print("base_pose_history:", _shape_dtype(base_pose_history))
    print("done_history:", _shape_dtype(done_history))
    print(
        "note: actual_traj is expressed in the chunk-start base frame "
        "(matches MshabTcpBaseToWorldActions); actual_traj_world keeps the raw simulator-world poses."
    )

    if not records:
        return

    print("\nRecords:")
    shown = min(max_records, len(records))
    for idx, record in enumerate(records[:shown]):
        pred_traj = record.get("pred_traj")
        mse_info = _traj_mse(record)
        if mse_info is not None:
            traj_mse = f"traj_mse={mse_info[0]:.8g} over H={mse_info[1]}, D={mse_info[2]}"
        else:
            traj_mse = "traj_mse=N/A"
        print(
            f"[{idx}] step={record.get('step')} env={record.get('env_idx')} "
            f"subtask={record.get('subtask')} target={record.get('target')} "
            f"state={_shape_dtype(record.get('state'))} "
            f"pred_actions={_shape_dtype(record.get('pred_actions'))} "
            f"pred_traj={_shape_dtype(pred_traj) if pred_traj is not None else 'None'} "
            f"actual_traj={_shape_dtype(record.get('actual_traj'))} "
            f"{traj_mse}"
        )
        chunk_base = record.get("chunk_base_pose_world")
        if isinstance(chunk_base, np.ndarray):
            print(f"    chunk_base_pose_world: {chunk_base}")
        if isinstance(record.get("actual_traj"), np.ndarray) and len(record["actual_traj"]):
            for sample_idx in range(min(4, len(record["actual_traj"]))):
                print(f"    actual_traj[{sample_idx}]:      ", record["actual_traj"][sample_idx])
        if pred_traj is not None and len(pred_traj):
            for sample_idx in range(min(4, len(pred_traj))):
                print(f"    pred_traj[{sample_idx}]:        ", pred_traj[sample_idx])
        actual_world = record.get("actual_traj_world")
        if isinstance(actual_world, np.ndarray) and len(actual_world):
            for sample_idx in range(min(4, len(actual_world))):
                print(f"    actual_traj_world[{sample_idx}]:", actual_world[sample_idx])
    if len(records) > shown:
        print(f"... {len(records) - shown} more records not shown")

    all_mse_rows: list[tuple[int, float, int, int]] = []
    pos_mse_rows: list[tuple[int, float, int]] = []
    for idx, record in enumerate(records):
        mse_info = _traj_mse(record)
        if mse_info is not None:
            mse, horizon, dims = mse_info
            all_mse_rows.append((idx, mse, horizon, dims))
        pred_traj = record.get("pred_traj")
        actual_traj = record.get("actual_traj")
        if (
            isinstance(pred_traj, np.ndarray)
            and isinstance(actual_traj, np.ndarray)
            and pred_traj.ndim == 2
            and actual_traj.ndim == 2
        ):
            horizon_p = min(len(pred_traj), len(actual_traj))
            if horizon_p > 0 and pred_traj.shape[-1] >= 3 and actual_traj.shape[-1] >= 3:
                d = pred_traj[:horizon_p, :3].astype(np.float64) - actual_traj[:horizon_p, :3].astype(np.float64)
                pos_mse_rows.append((idx, float(np.mean(d * d)), horizon_p))
    print("\nTrajectory MSE (chunk-start base frame):")
    if not all_mse_rows:
        print("No pred_traj/actual_traj pairs available.")
        return
    weighted_sum = sum(mse * horizon * dims for _, mse, horizon, dims in all_mse_rows)
    total_count = sum(horizon * dims for _, _, horizon, dims in all_mse_rows)
    print(f"chunks_with_mse: {len(all_mse_rows)} / {len(records)}")
    print(f"mean_chunk_mse: {np.mean([mse for _, mse, _, _ in all_mse_rows]):.8g}")
    print(f"weighted_mse: {weighted_sum / total_count:.8g} over {total_count} scalar values")
    if pos_mse_rows:
        pos_weighted = sum(mse * horizon * 3 for _, mse, horizon in pos_mse_rows)
        pos_count = sum(horizon * 3 for _, _, horizon in pos_mse_rows)
        print(
            f"position_only_weighted_mse: {pos_weighted / pos_count:.8g} over {pos_count} xyz scalars "
            "(quaternion convention does not affect this number)"
        )
    for idx, mse, horizon, dims in all_mse_rows:
        print(f"  record {idx}: mse={mse:.8g}, H={horizon}, D={dims}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--max-records", type=int, default=8)
    parser.add_argument(
        "--allow-missing-pred-traj",
        action="store_true",
        help="Allow traces from non-trajectory policies that do not return pred_traj.",
    )
    args = parser.parse_args()

    trace = _load_trace(args.trace_path)
    print_summary(trace, max_records=args.max_records)
    errors = validate_trace(trace, require_pred_traj=not args.allow_missing_pred_traj)
    print("\nValidation:")
    if errors:
        print(f"FAIL ({len(errors)} issue(s))")
        for error in errors:
            print(" -", error)
        raise SystemExit(1)
    print("PASS: trace contents and time alignment are consistent.")


if __name__ == "__main__":
    main()
