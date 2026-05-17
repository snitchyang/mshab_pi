#!/usr/bin/env python3
"""Augment websocket_pi trace records with trajectory-predictor outputs.

Given a ``websocket_pi_inference_trace.pt`` and a trained trajectory predictor checkpoint,
this script adds ``record["pred_traj_predictor"]`` for each chunk record.

Expected alignment (as requested):
  - If original chunk length is 32, predictor input uses:
      qpos at chunk start + first 31 actions
    and predicts the next 31 tcp poses.
  - This is controlled by predictor horizon from checkpoint config (or --horizon override).
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch

_SCRIPT = Path(__file__).resolve()
_OPI_ROOT = _SCRIPT.parent.parent.parent
_OPI_SRC = _OPI_ROOT / "src"
if _OPI_SRC.is_dir() and str(_OPI_SRC) not in sys.path:
    sys.path.insert(0, str(_OPI_SRC))

from openpi.models_pytorch.decoders import TrajectoryPredictor


def _load_trace(path: Path) -> Dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "records" not in obj or not isinstance(obj["records"], list):
        raise ValueError(f"{path} is not a valid websocket trace dict with a records list")
    return obj


def _strip_mshab_gripper(action: np.ndarray) -> np.ndarray:
    """13-D MSHAB action -> 12-D action without gripper."""
    if action.shape[-1] == 12:
        return action
    if action.shape[-1] < 13:
        raise ValueError(f"Expected action dim >= 12, got {action.shape[-1]}")
    return np.concatenate([action[..., :7], action[..., 8:13]], axis=-1)


def _build_predictor_from_ckpt(ckpt: Dict[str, Any], args: argparse.Namespace) -> TrajectoryPredictor:
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    horizon = int(args.horizon if args.horizon is not None else cfg.get("horizon", 31))
    qpos_dim = int(args.qpos_dim if args.qpos_dim is not None else cfg.get("qpos_dim", 12))
    action_dim = int(args.action_dim if args.action_dim is not None else cfg.get("action_dim", 12))
    trajectory_dim = int(args.trajectory_dim if args.trajectory_dim is not None else cfg.get("trajectory_dim", 7))

    model = TrajectoryPredictor(
        qpos_dim=qpos_dim,
        action_dim=action_dim,
        trajectory_dim=trajectory_dim,
        horizon=horizon,
        encoder_type=str(cfg.get("encoder_type", "transformer")),
        mlp_hidden_dims=tuple(cfg.get("mlp_hidden_dims", (512, 512))),
        transformer_hidden_dim=int(cfg.get("transformer_hidden_dim", 256)),
        transformer_num_layers=int(cfg.get("transformer_num_layers", 4)),
        transformer_dim_feedforward=int(cfg.get("transformer_dim_feedforward", 1024)),
        transformer_n_head=int(cfg.get("transformer_n_head", 8)),
        use_positional_encoding=bool(cfg.get("use_positional_encoding", True)),
        latent_dim=int(cfg.get("latent_dim", 256)),
        concat_most_recent_obs=bool(cfg.get("concat_most_recent_obs", False)),
    )
    state = ckpt.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint missing model_state_dict")
    model.load_state_dict(state, strict=True)
    return model


def _traj_element_l1(
    pred: np.ndarray, actual: np.ndarray
) -> Optional[tuple[float, int, int]]:
    """Mean |pred - actual| over aligned (H, D); returns (mean_l1, horizon, dims)."""
    if pred.ndim != 2 or actual.ndim != 2:
        return None
    h = min(len(pred), len(actual))
    d = min(pred.shape[-1], actual.shape[-1])
    if h == 0 or d == 0:
        return None
    diff = pred[:h, :d].astype(np.float64) - actual[:h, :d].astype(np.float64)
    return float(np.mean(np.abs(diff))), h, d


def _traj_xyz_l1(pred: np.ndarray, actual: np.ndarray) -> Optional[tuple[float, int, int]]:
    """Mean |pred - actual| over position dims (up to first 3 per row). Returns (mean_l1, H, D)."""
    if pred.ndim != 2 or actual.ndim != 2:
        return None
    h = min(len(pred), len(actual))
    if h == 0:
        return None
    d = min(3, pred.shape[-1], actual.shape[-1])
    if d == 0:
        return None
    diff = pred[:h, :d].astype(np.float64) - actual[:h, :d].astype(np.float64)
    return float(np.mean(np.abs(diff))), h, d


def _weighted_mean_l1(rows: list[tuple[float, int, int]]) -> tuple[float, int]:
    """Scalar-weighted mean L1: sum(mean_i * n_i) / sum(n_i). Returns (value, total_elements)."""
    if not rows:
        return float("nan"), 0
    num = sum(mean_l1 * h * d for mean_l1, h, d in rows)
    den = sum(h * d for _, h, d in rows)
    return float(num / den), den


def _weighted_mean_xyz_l1(rows: list[tuple[float, int, int]]) -> tuple[float, int]:
    if not rows:
        return float("nan"), 0
    num = sum(mean_l1 * h * d for mean_l1, h, d in rows)
    den = sum(h * d for _, h, d in rows)
    return float(num / den), den


def _record_qpos(record: Dict[str, Any], qpos_dim: int) -> Optional[np.ndarray]:
    q = record.get("chunk_qpos")
    if q is None:
        q = record.get("state")
    if q is None:
        return None
    arr = np.asarray(q, dtype=np.float32).reshape(-1)
    if arr.shape[0] < qpos_dim:
        return None
    return arr[:qpos_dim]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True, help="Input websocket_pi_inference_trace.pt")
    p.add_argument("--predictor-ckpt", type=Path, required=True, help="Trajectory predictor checkpoint (.pt)")
    p.add_argument("--out", type=Path, default=None, help="Output trace path; default: <trace>_with_predictor.pt")
    p.add_argument("--device", type=str, default="cuda:0", help="Torch device")
    p.add_argument("--horizon", type=int, default=None, help="Override predictor horizon")
    p.add_argument("--qpos-dim", type=int, default=None, help="Override qpos dim")
    p.add_argument("--action-dim", type=int, default=None, help="Override action dim")
    p.add_argument("--trajectory-dim", type=int, default=None, help="Override output trajectory dim")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    trace_path = args.trace.expanduser().resolve()
    ckpt_path = args.predictor_ckpt.expanduser().resolve()
    out_path = (
        args.out.expanduser().resolve()
        if args.out is not None
        else trace_path.with_name(trace_path.stem + "_with_predictor.pt")
    )

    trace = _load_trace(trace_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint: {ckpt_path}")

    model = _build_predictor_from_ckpt(ckpt, args)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = model.to(device)
    model.eval()

    horizon = int(model.horizon)
    qpos_dim = int(model.qpos_dim)
    action_dim = int(model.action_dim)
    traj_dim = int(model.trajectory_dim)

    updated = 0
    skipped = 0
    with torch.no_grad():
        for record in trace["records"]:
            pred_actions = record.get("pred_actions")
            if pred_actions is None:
                skipped += 1
                continue
            actions = np.asarray(pred_actions, dtype=np.float32)
            if actions.ndim != 2 or actions.shape[0] < horizon:
                skipped += 1
                continue

            qpos = _record_qpos(record, qpos_dim)
            if qpos is None:
                skipped += 1
                continue

            try:
                actions = _strip_mshab_gripper(actions)
            except ValueError:
                skipped += 1
                continue
            if actions.shape[1] < action_dim:
                skipped += 1
                continue

            x_act = torch.from_numpy(actions[:horizon, :action_dim]).unsqueeze(0).to(device)
            x_qpos = torch.from_numpy(qpos).unsqueeze(0).to(device)
            pred = model(x_qpos, x_act)[0].detach().cpu().float().numpy()
            record["pred_traj_predictor"] = np.asarray(pred[:, :traj_dim], dtype=np.float32)
            updated += 1

    trace["trajectory_predictor_meta"] = {
        "checkpoint": str(ckpt_path),
        "horizon": horizon,
        "qpos_dim": qpos_dim,
        "action_dim": action_dim,
        "trajectory_dim": traj_dim,
        "num_records_updated": updated,
        "num_records_skipped": skipped,
    }

    pi_l1_rows: list[tuple[float, int, int]] = []
    pi_xyz_rows: list[tuple[float, int, int]] = []
    pred_l1_rows: list[tuple[float, int, int]] = []
    pred_xyz_rows: list[tuple[float, int, int]] = []
    pi_vs_pred_l1_rows: list[tuple[float, int, int]] = []
    pi_vs_pred_xyz_rows: list[tuple[float, int, int]] = []
    for record in trace["records"]:
        pred_pi = record.get("pred_traj")
        pred_aux = record.get("pred_traj_predictor")
        if isinstance(pred_pi, np.ndarray) and isinstance(pred_aux, np.ndarray):
            row = _traj_element_l1(pred_pi, pred_aux)
            if row is not None:
                pi_vs_pred_l1_rows.append(row)
            xyz = _traj_xyz_l1(pred_pi, pred_aux)
            if xyz is not None:
                pi_vs_pred_xyz_rows.append(xyz)

        actual = record.get("actual_traj")
        if not isinstance(actual, np.ndarray) or actual.ndim != 2:
            continue
        if isinstance(pred_pi, np.ndarray):
            row = _traj_element_l1(pred_pi, actual)
            if row is not None:
                pi_l1_rows.append(row)
            xyz = _traj_xyz_l1(pred_pi, actual)
            if xyz is not None:
                pi_xyz_rows.append(xyz)
        if isinstance(pred_aux, np.ndarray):
            row = _traj_element_l1(pred_aux, actual)
            if row is not None:
                pred_l1_rows.append(row)
            xyz = _traj_xyz_l1(pred_aux, actual)
            if xyz is not None:
                pred_xyz_rows.append(xyz)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trace, out_path)
    print(f"Updated {updated} records (skipped {skipped}); wrote {out_path}")

    w_pi, n_pi = _weighted_mean_l1(pi_l1_rows)
    w_pi_xyz, n_pi_xyz = _weighted_mean_xyz_l1(pi_xyz_rows)
    w_pred, n_pred = _weighted_mean_l1(pred_l1_rows)
    w_pred_xyz, n_pred_xyz = _weighted_mean_xyz_l1(pred_xyz_rows)
    w_pi_pred, n_pi_pred = _weighted_mean_l1(pi_vs_pred_l1_rows)
    w_pi_pred_xyz, n_pi_pred_xyz = _weighted_mean_xyz_l1(pi_vs_pred_xyz_rows)
    print(
        "L1 vs actual_traj (chunk-start base frame; aligned H=min(len(pred),len(actual)), "
        "D=min(pred_dim,actual_dim)):"
    )
    if n_pi:
        print(
            f"  pred_traj (Pi):              weighted_mean_L1={w_pi:.8g} over {n_pi} scalars "
            f"({len(pi_l1_rows)} chunks); xyz_only={w_pi_xyz:.8g} over {n_pi_xyz} position scalars"
        )
    else:
        print("  pred_traj (Pi):              no valid pred_traj/actual_traj pairs")
    if n_pred:
        print(
            f"  pred_traj_predictor:         weighted_mean_L1={w_pred:.8g} over {n_pred} scalars "
            f"({len(pred_l1_rows)} chunks); xyz_only={w_pred_xyz:.8g} over {n_pred_xyz} position scalars"
        )
    else:
        print("  pred_traj_predictor:         no valid pred_traj_predictor/actual_traj pairs")

    print(
        "L1 pred_traj (Pi) vs pred_traj_predictor (same alignment: H=min(len(pi),len(pred)), "
        "D=min(pi_dim,pred_dim)):"
    )
    if n_pi_pred:
        print(
            f"  Pi vs trajectory_predictor: weighted_mean_L1={w_pi_pred:.8g} over {n_pi_pred} scalars "
            f"({len(pi_vs_pred_l1_rows)} chunks); xyz_only={w_pi_pred_xyz:.8g} over {n_pi_pred_xyz} position scalars"
        )
    else:
        print("  Pi vs trajectory_predictor: no valid pred_traj / pred_traj_predictor pairs")


if __name__ == "__main__":
    main()

