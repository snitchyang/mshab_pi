import gymnasium as gym

from mani_skill import ASSET_DIR
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

import mshab.envs
from mshab.envs.planner import plan_data_from_file
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import os


task = "set_table" # "tidy_house", "prepare_groceries", or "set_table"
subtask = "pick"    # "sequential", "pick", "place", "open", "close"
                    # NOTE: sequential loads the full task, e.g pick -> place -> ...
                    #     while pick, place, etc only simulate a single subtask each episode
split = "train"     # "train", "val"


REARRANGE_DIR = ASSET_DIR / "scene_datasets/replica_cad_dataset/rearrange"

plan_data = plan_data_from_file(
    REARRANGE_DIR / "task_plans" / task / subtask / split / "all.json"
)
spawn_data_fp = REARRANGE_DIR / "spawn_data" / task / subtask / split / "spawn_data.pt"

env = gym.make(
    f"{subtask.capitalize()}SubtaskTrain-v0",
    # Simulation args
    num_envs=63,  # RCAD has 63 train scenes, so 252 envs -> 4 parallel envs reserved for each scene
    obs_mode="rgbd",
    # sensor_configs=dict(width=320, height=240),
    sim_backend="gpu",
    robot_uids="fetch",
    control_mode="pd_joint_delta_pos",
    # Rendering args
    reward_mode="normalized_dense",
    render_mode="rgb_array",
    shader_dir="minimal",
    # TimeLimit args
    max_episode_steps=200,
    # SequentialTask args
    task_plans=plan_data.plans,
    scene_builder_cls=plan_data.dataset,
    # SubtaskTrain args
    spawn_data_fp=spawn_data_fp,
    # optional: additional env_kwargs
    require_build_configs_repeated_equally_across_envs=False,
)

# add env wrappers here

venv = ManiSkillVectorEnv(
    env,
    max_episode_steps=1000,  # set manually based on task
    ignore_terminations=True,  # set to False for partial resets
)

# add vector env wrappers here

def print_types(d, indent=0):
    """
    递归打印字典每个键对应值的类型
    对 torch.Tensor 显示维度
    """
    for key, value in d.items():
        prefix = "  " * indent
        if isinstance(value, dict):
            print(f"{prefix}{key}: dict")
            print_types(value, indent + 1)
        elif isinstance(value, (list, tuple)):
            print(f"{prefix}{key}: {type(value).__name__}")
            for i, item in enumerate(value):
                item_prefix = "  " * (indent + 1)
                if isinstance(item, torch.Tensor):
                    print(f"{item_prefix}[{i}]: Tensor{tuple(item.shape)}")
                elif isinstance(item, dict):
                    print(f"{item_prefix}[{i}]: dict")
                    print_types(item, indent + 2)
                else:
                    print(f"{item_prefix}[{i}]: {type(item).__name__}")
        elif isinstance(value, torch.Tensor):
            print(f"{prefix}{key}: Tensor{tuple(value.shape)}")
        else:
            print(f"{prefix}{key}: {type(value).__name__}")

obs, info = venv.reset()
print_types(obs)
print(info)

def save_rgb(rgb_tensor, save_path):
    """
    rgb_tensor: Tensor, shape (1, H, W, 3), float32, range [0, 1]
    """
    # 取 batch 中第 0 个 env
    rgb = rgb_tensor[0]  # (H, W, 3)

    # Tensor -> numpy
    rgb = rgb.detach().cpu().numpy()

    # 保存
    Image.fromarray(rgb).save(save_path)


# ======================
# 创建保存目录
# ======================
os.makedirs("obs_images", exist_ok=True)

# ======================
# 保存 fetch_head RGB
# ======================
save_rgb(
    obs["sensor_data"]["fetch_head"]["rgb"],
    "obs_images/fetch_head_rgb.png"
)

# ======================
# 保存 fetch_hand RGB
# ======================
save_rgb(
    obs["sensor_data"]["fetch_hand"]["rgb"],
    "obs_images/fetch_hand_rgb.png"
)

print("Saved fetch_head and fetch_hand RGB images.")