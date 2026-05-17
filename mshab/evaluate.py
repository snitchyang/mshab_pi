import json
import random
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dacite import from_dict
from omegaconf import OmegaConf
from tqdm import tqdm

from gymnasium import spaces
import torch
import numpy as np
from scipy.spatial.transform import Rotation as _R

# ManiSkill specific imports
import mani_skill.envs
from mani_skill import ASSET_DIR
from mani_skill.utils import common
from mani_skill.utils.structs.pose import vectorize_pose

from mshab.agents.bc import Agent as BCAgent
from mshab.agents.dp import Agent as DPAgent
from mshab.agents.ppo import Agent as PPOAgent
from mshab.agents.sac import Agent as SACAgent
from mshab.agents.debug import Agent as DebugAgent
from mshab.agents.websocket_pi import Agent as WebSocketPiAgent
from mshab.agents.websocket_pi_collect import Agent as WebSocketPiCollectAgent
from mshab.agents.websocket.agent import Agent as WebSocketPolicyAgent
from mshab.envs.make import EnvConfig, make_env
from mshab.envs.planner import CloseSubtask, OpenSubtask, PickSubtask, PlaceSubtask
from mshab.utils.array import recursive_slice, to_tensor
from mshab.utils.config import parse_cfg
from mshab.utils.logger import Logger, LoggerConfig
from mshab.utils.time import NonOverlappingTimeProfiler


if TYPE_CHECKING:
    from mshab.envs import SequentialTaskEnv

POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS = dict(
    bc_placed_500=dict(
        prepare_groceries=dict(
            place=["all"],
        ),
    ),
    bc_dropped_500=dict(
        prepare_groceries=dict(
            place=["all"],
        ),
    ),
    bc_placed_dropped_500=dict(
        prepare_groceries=dict(
            place=["all"],
        ),
    ),
    bc=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    dp=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    rl=dict(
        tidy_house=dict(
            pick=[
                "002_master_chef_can",
                "003_cracker_box",
                "004_sugar_box",
                "005_tomato_soup_can",
                "007_tuna_fish_can",
                "008_pudding_box",
                "009_gelatin_box",
                "010_potted_meat_can",
                "024_bowl",
                "all",
            ],
            place=[
                "002_master_chef_can",
                "003_cracker_box",
                "004_sugar_box",
                "005_tomato_soup_can",
                "007_tuna_fish_can",
                "008_pudding_box",
                "009_gelatin_box",
                "010_potted_meat_can",
                "024_bowl",
                "all",
            ],
            navigate=["all"],
        ),
        prepare_groceries=dict(
            pick=[
                "002_master_chef_can",
                "003_cracker_box",
                "004_sugar_box",
                "005_tomato_soup_can",
                "007_tuna_fish_can",
                "008_pudding_box",
                "009_gelatin_box",
                "010_potted_meat_can",
                "024_bowl",
                "all",
            ],
            place=[
                "002_master_chef_can",
                "003_cracker_box",
                "004_sugar_box",
                "005_tomato_soup_can",
                "007_tuna_fish_can",
                "008_pudding_box",
                "009_gelatin_box",
                "010_potted_meat_can",
                "024_bowl",
                "all",
            ],
            navigate=["all"],
        ),
        set_table=dict(
            pick=["013_apple", "024_bowl", "all"],
            place=["013_apple", "024_bowl", "all"],
            navigate=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    websocket=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    debug=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    websocket_pi=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
    websocket_pi_collect=dict(
        tidy_house=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        prepare_groceries=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
        ),
        set_table=dict(
            pick=["all"],
            place=["all"],
            navigate=["all"],
            open=["fridge", "kitchen_counter"],
            close=["fridge", "kitchen_counter"],
        ),
    ),
)


@dataclass
class EvalConfig:
    seed: int
    task: str
    eval_env: EnvConfig
    logger: LoggerConfig

    policy_type: str = "rl_per_obj"
    max_trajectories: int = 1000
    save_trajectory: bool = False

    # Websocket agent config (used when policy_type == "websocket")
    websocket_url: str = "127.0.0.1:29060"
    websocket_prompt: str = ""

    # OpenPI ``serve_policy.py`` WebSocket client (policy_type == "websocket_pi")
    websocket_pi_url: str = "127.0.0.1:8001"
    websocket_pi_prompt: str = ""
    websocket_pi_action_buffer_size: int = 1
    websocket_pi_save_inference_trace: bool = True
    websocket_pi_inference_trace_path: str = ""
    websocket_pi_collect_export_path: str = ""
    websocket_pi_collect_rgb_key: str = "fetch_head_rgb"
    websocket_pi_collect_depth_key: str = "fetch_head_depth"
    websocket_pi_collect_include_depth_dataset: bool = True
    websocket_pi_collect_action_noise_std: float = 0.0
    websocket_pi_collect_action_noise_clip: float = -1.0
    websocket_pi_collect_restart_every_trajectories: int = 0

    # Debug agent config (used when policy_type == "debug")
    debug_npy_path: str = "/data/user/zyang736/lingbot-va/actions.npy"

    policy_key: str = field(init=False)
    ckpt_path: str = None

    def __post_init__(self):
        assert self.task in ["tidy_house", "prepare_groceries", "set_table"]
        assert self.task in self.eval_env.task_plan_fp

        assert self.policy_type in ["rl_all_obj", "rl_per_obj"] + list(
            POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS.keys()
        )
        self.policy_key = (
            self.policy_type.split("_")[0]
            if "rl" in self.policy_type
            else self.policy_type
        )

        self.logger.exp_cfg = asdict(self)
        del self.logger.exp_cfg["logger"]["exp_cfg"]


def get_mshab_train_cfg(cfg: EvalConfig) -> EvalConfig:
    return from_dict(data_class=EvalConfig, data=OmegaConf.to_container(cfg))


def eval(cfg: EvalConfig):
    # timer
    timer = NonOverlappingTimeProfiler()

    # seeding
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True

    # NOTE (arth): mps backend on macs not supported since some fns aren't implemented
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------------------------------------
    # ENVS
    # -------------------------------------------------------------------------------------------------

    logger = Logger(
        logger_cfg=cfg.logger,
        save_fn=None,
    )
    eval_envs = make_env(
        cfg.eval_env,
        video_path=logger.eval_video_path,
    )
    uenv: SequentialTaskEnv = eval_envs.unwrapped
    eval_obs, _ = eval_envs.reset(seed=cfg.seed, options=dict(reconfigure=True))
    if uenv.render_mode == "human":
        # from mani_skill import logger as ms_logger

        uenv.render()

        _original_after_control_step = uenv._after_control_step
        _original_after_simulation_step = uenv._after_simulation_step

        time_per_sim_step = uenv.control_timestep / uenv._sim_steps_per_control

        def wrapped_after_control_step(self):
            _original_after_control_step()

            # self._realtime_drift += time.time() - self._control_step_end_time
            # if abs(self._realtime_drift) > 1e-3:
            #     ms_logger.warning(
            #         f"Approx _step_action realtime drift of {self._realtime_drift}"
            #     )

            self._control_step_start_time = time.time()
            self._cur_sim_step = 0
            self._control_step_end_time = (
                self._control_step_start_time + self.control_timestep
            )

        def wrapped_after_simulation_step(self):
            _original_after_simulation_step()
            if getattr(self, "_control_step_start_time", None) is None:
                self._control_step_start_time = time.time()
                self._cur_sim_step = 0
                self._control_step_end_time = (
                    self._control_step_start_time + self.control_timestep
                )
                self._realtime_drift = 0

            step_end_time = self._control_step_start_time + (
                time_per_sim_step * (self._cur_sim_step + 1)
            )
            if time.time() < step_end_time:
                if self.gpu_sim_enabled:
                    self.scene._gpu_fetch_all()
                self.render()
                sleep_time = step_end_time - time.time()
                if sleep_time > 0:
                    time.sleep(sleep_time)
            self._cur_sim_step += 1

        uenv._after_control_step = wrapped_after_control_step.__get__(uenv)
        uenv._after_simulation_step = wrapped_after_simulation_step.__get__(uenv)

    # -------------------------------------------------------------------------------------------------
    # SPACES
    # -------------------------------------------------------------------------------------------------

    obs_space = uenv.single_observation_space
    act_space = uenv.single_action_space

    # -------------------------------------------------------------------------------------------------
    # AGENT
    # -------------------------------------------------------------------------------------------------

    # TODO (arth): make this oop, originally this was easier but with 4 algos it's getting messy
    dp_action_history = deque([])
    websocket_agent = None
    websocket_pi_agent = None
    websocket_pi_collect_agent = None
    debug_agent = None
    websocket_pi_trace_records = []
    websocket_pi_tcp_pose_history = []
    websocket_pi_base_pose_history = []
    websocket_pi_qpos_history = []
    websocket_pi_done_history = []

    def current_tcp_pose_np():
        return vectorize_pose(uenv.agent.tcp_pose).detach().cpu().numpy().copy()

    def current_base_pose_np():
        # World-frame pose of the robot base link (SAPIEN convention: [x,y,z, qw,qx,qy,qz]).
        # Used as the reference frame ("chunk frame 0") for trajectory alignment with training,
        # mirroring `_integrate_base_velocities_mshab` whose `poses[0] = (0, 0, 0)` seeds the
        # `MshabTcpBaseToWorldActions` "world" frame at the chunk-start base pose.
        return vectorize_pose(uenv.agent.base_link.pose).detach().cpu().numpy().copy()

    def current_qpos_np():
        # Robot qpos at the current simulator step for each env; used to mark chunk frame-0 state.
        return uenv.agent.robot.qpos[..., 3:].detach().cpu().numpy().copy()

    def _world_tcp_seq_to_chunk_frame(tcp_world_seq: np.ndarray, base_world_0: np.ndarray) -> np.ndarray:
        """Re-express world-frame TCP poses ``(T, 7)`` in the chunk's first-frame base frame.

        Mirrors :func:`openpi.transforms._tcp_wrt_base_to_world_mshab` exactly (including its
        scipy ``from_quat`` treatment of the SAPIEN ``wxyz`` quaternion as ``xyzw``), so the
        result lives in the *same* convention as the model's ``pred_traj`` after the training
        pipeline -- positions are in the base-at-chunk-start frame and quaternions are
        comparable element-wise with ``pred_traj[:, 3:7]``.

        Inputs are SAPIEN 7-D poses ``[x, y, z, qw, qx, qy, qz]`` in the simulation world frame;
        only the base's z-rotation is used (Fetch's mobile base on a flat floor). The base z
        is subtracted as well so the output matches what the dataset's
        ``tcp_pose_wrt_base = vectorize_pose(base.inv() * tcp.pose)`` produces (and therefore
        what training fits ``pred_traj`` to at chunk frame 0).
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

    def attach_websocket_pi_records(env_idx, subtask_name, target_name):
        if not cfg.websocket_pi_save_inference_trace or websocket_pi_agent is None:
            return
        records = websocket_pi_agent.pop_latest_inference_records()
        if not records:
            return
        global_env_idxs = torch.where(env_idx)[0].detach().cpu().numpy()
        for record in records:
            local_index = int(record.pop("local_index"))
            if local_index >= len(global_env_idxs):
                continue
            record.update(
                step=int(step_num),
                env_idx=int(global_env_idxs[local_index]),
                subtask=subtask_name,
                target=target_name,
            )
            websocket_pi_trace_records.append(record)

    def get_policy_act_fn(algo_cfg_path, algo_ckpt_path):
        nonlocal websocket_agent, websocket_pi_agent, websocket_pi_collect_agent, debug_agent
        if cfg.policy_key == "websocket":
            if websocket_agent is None:
                websocket_agent = WebSocketPolicyAgent(
                    url=cfg.websocket_url,
                    single_act_shape=act_space.shape,
                    prompt=cfg.websocket_prompt or cfg.task,
                )
            policy_act_fn = lambda obs: websocket_agent(obs)
            return policy_act_fn
        if cfg.policy_key == "websocket_pi":
            if websocket_pi_agent is None:
                websocket_pi_agent = WebSocketPiAgent(
                    url=cfg.websocket_pi_url,
                    single_act_shape=act_space.shape,
                    prompt=cfg.websocket_pi_prompt or cfg.task,
                    action_buffer_size=cfg.websocket_pi_action_buffer_size,
                    record_inference_trace=cfg.websocket_pi_save_inference_trace,
                )
            policy_act_fn = lambda obs: websocket_pi_agent(obs)
            return policy_act_fn
        if cfg.policy_key == "websocket_pi_collect":
            if websocket_pi_collect_agent is None:
                if cfg.websocket_pi_collect_action_noise_std <= 0:
                    raise ValueError(
                        "websocket_pi_collect_action_noise_std must be > 0 to increase data diversity."
                    )
                noise_clip = (
                    None
                    if cfg.websocket_pi_collect_action_noise_clip is None
                    or cfg.websocket_pi_collect_action_noise_clip < 0
                    else cfg.websocket_pi_collect_action_noise_clip
                )
                websocket_pi_collect_agent = WebSocketPiCollectAgent(
                    url=cfg.websocket_pi_url,
                    single_act_shape=act_space.shape,
                    prompt=cfg.websocket_pi_prompt or cfg.task,
                    action_buffer_size=cfg.websocket_pi_action_buffer_size,
                    record_inference_trace=False,
                    collect_rgb_key=cfg.websocket_pi_collect_rgb_key,
                    collect_depth_key=cfg.websocket_pi_collect_depth_key,
                    action_noise_std=cfg.websocket_pi_collect_action_noise_std,
                    action_noise_clip=noise_clip,
                )
            policy_act_fn = lambda obs: websocket_pi_collect_agent(obs)
            return policy_act_fn
        if cfg.policy_key == "bc":
            policy = BCAgent(eval_obs, act_space.shape)
            policy.eval()
            policy.load_state_dict(
                torch.load(algo_ckpt_path, map_location=device)["agent"]
            )
            policy.to(device)
            policy_act_fn = lambda obs: policy(obs)
            print(f"Loaded BC policy from {algo_ckpt_path}")
            return policy_act_fn
        if str(algo_cfg_path) == "debug":
            if debug_agent is None:
                if not cfg.debug_npy_path:
                    raise ValueError("debug_npy_path must be set when policy_type == 'debug'")
                debug_agent = DebugAgent(npy_path=cfg.debug_npy_path)
            policy_act_fn = lambda obs: debug_agent(obs)
            return policy_act_fn

        algo_cfg = parse_cfg(default_cfg_path=algo_cfg_path).algo
        if algo_cfg.name == "ppo":
            policy = PPOAgent(eval_obs, act_space.shape)
            policy.eval()
            policy.load_state_dict(
                torch.load(algo_ckpt_path, map_location=device)["agent"]
            )
            policy.to(device)
            policy_act_fn = lambda obs: policy.get_action(obs, deterministic=True)
        elif algo_cfg.name == "sac":
            pixels_obs_space: spaces.Dict = obs_space["pixels"]
            state_obs_space: spaces.Box = obs_space["state"]
            model_pixel_obs_space = dict()
            for k, space in pixels_obs_space.items():
                shape, low, high, dtype = (
                    space.shape,
                    space.low,
                    space.high,
                    space.dtype,
                )
                if len(shape) == 4:
                    shape = (shape[0] * shape[1], shape[-2], shape[-1])
                    low = low.reshape((-1, *low.shape[-2:]))
                    high = high.reshape((-1, *high.shape[-2:]))
                model_pixel_obs_space[k] = spaces.Box(low, high, shape, dtype)
            model_pixel_obs_space = spaces.Dict(model_pixel_obs_space)
            policy = SACAgent(
                model_pixel_obs_space,
                state_obs_space.shape,
                act_space.shape,
                actor_hidden_dims=list(algo_cfg.actor_hidden_dims),
                critic_hidden_dims=list(algo_cfg.critic_hidden_dims),
                critic_layer_norm=algo_cfg.critic_layer_norm,
                critic_dropout=algo_cfg.critic_dropout,
                encoder_pixels_feature_dim=algo_cfg.encoder_pixels_feature_dim,
                encoder_state_feature_dim=algo_cfg.encoder_state_feature_dim,
                cnn_features=list(algo_cfg.cnn_features),
                cnn_filters=list(algo_cfg.cnn_filters),
                cnn_strides=list(algo_cfg.cnn_strides),
                cnn_padding=algo_cfg.cnn_padding,
                log_std_min=algo_cfg.actor_log_std_min,
                log_std_max=algo_cfg.actor_log_std_max,
                device=device,
            )
            policy.eval()
            policy.load_state_dict(
                torch.load(algo_ckpt_path, map_location=device)["agent"]
            )
            policy.to(device)
            policy_act_fn = lambda obs: policy.actor(
                obs["pixels"],
                obs["state"],
                compute_pi=False,
                compute_log_pi=False,
            )[0]
        elif algo_cfg.name == "diffusion_policy":
            assert cfg.eval_env.continuous_task
            assert cfg.eval_env.stack is not None and cfg.eval_env.frame_stack is None
            policy = DPAgent(
                single_observation_space=obs_space,
                single_action_space=act_space,
                obs_horizon=algo_cfg.obs_horizon,
                act_horizon=algo_cfg.act_horizon,
                pred_horizon=algo_cfg.pred_horizon,
                diffusion_step_embed_dim=algo_cfg.diffusion_step_embed_dim,
                unet_dims=algo_cfg.unet_dims,
                n_groups=algo_cfg.n_groups,
                device=device,
            )
            policy.eval()
            policy.load_state_dict(
                torch.load(algo_ckpt_path, map_location=device)["agent"]
            )
            policy.to(device)

            def get_dp_act(obs):
                if len(dp_action_history) == 0:
                    dp_action_history.extend(policy.get_action(obs).transpose(0, 1))

                return dp_action_history.popleft()

            policy_act_fn = get_dp_act
        else:
            raise NotImplementedError(f"algo {algo_cfg.name} not supported")
        policy_act_fn(to_tensor(eval_obs, device=device, dtype="float"))
        return policy_act_fn

    mshab_ckpt_dir = ASSET_DIR / "mshab_checkpoints"
    if not mshab_ckpt_dir.exists():
        mshab_ckpt_dir = Path("mshab_checkpoints")

    policies = dict()
    for subtask_name, subtask_targs in POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS[
        cfg.policy_key
    ][cfg.task].items():
        policies[subtask_name] = dict()
        for targ_name in subtask_targs:
            if cfg.policy_key == "websocket":
                policies[subtask_name][targ_name] = get_policy_act_fn(None, None)
            elif cfg.policy_key == "websocket_pi":
                policies[subtask_name][targ_name] = get_policy_act_fn(None, None)
            elif cfg.policy_key == "websocket_pi_collect":
                policies[subtask_name][targ_name] = get_policy_act_fn(None, None)
            elif cfg.policy_key == "debug":
                policies[subtask_name][targ_name] = get_policy_act_fn("debug", None)
            else:
                cfg_path = (
                    mshab_ckpt_dir
                    / cfg.policy_key
                    / cfg.task
                    / subtask_name
                    / targ_name
                    / "config.yml"
                )
                ckpt_path = (
                    mshab_ckpt_dir
                    / cfg.policy_key
                    / cfg.task
                    / subtask_name
                    / targ_name
                    / "policy.pt"
                )
                if cfg.policy_key == "bc":
                    ckpt_path = cfg.ckpt_path
                policies[subtask_name][targ_name] = get_policy_act_fn(
                    cfg_path, ckpt_path
                )

    def act(obs):
        with torch.no_grad():
            with torch.device(device):
                action = torch.zeros(eval_envs.num_envs, *act_space.shape)

                # get subtask_type for subtask policy querying
                subtask_pointer = uenv.subtask_pointer.clone()
                get_subtask_type = lambda: uenv.task_ids[
                    torch.clip(
                        subtask_pointer,
                        max=len(uenv.task_plan) - 1,
                    )
                ]
                subtask_type = get_subtask_type()

                # find correct envs for each subtask policy
                pick_env_idx = subtask_type == 0
                place_env_idx = subtask_type == 1
                navigate_env_idx = subtask_type == 2
                open_env_idx = subtask_type == 3
                close_env_idx = subtask_type == 4

                # get targ names to query per-obj policies
                sapien_obj_names = [None] * uenv.num_envs
                for env_num, subtask_num in enumerate(
                    torch.clip(subtask_pointer, max=len(uenv.task_plan) - 1)
                ):
                    subtask = uenv.task_plan[subtask_num]
                    if isinstance(subtask, PickSubtask) or isinstance(
                        subtask, PlaceSubtask
                    ):
                        sapien_obj_names[env_num] = (
                            uenv.subtask_objs[subtask_num]._objs[env_num].name
                        )
                    elif isinstance(subtask, OpenSubtask) or isinstance(
                        subtask, CloseSubtask
                    ):
                        sapien_obj_names[env_num] = (
                            uenv.subtask_articulations[subtask_num]._objs[env_num].name
                        )
                targ_names = []
                for sapien_on in sapien_obj_names:
                    if sapien_on is None:
                        targ_names.append(None)
                    else:
                        for tn in task_targ_names:
                            if tn in sapien_on:
                                targ_names.append(tn)
                                break
                assert len(targ_names) == uenv.num_envs

                # if policy_type == "rl_per_obj" or doing open/close env, need to query per-obj policy
                if (
                    cfg.policy_type == "rl_per_obj"
                    or torch.any(open_env_idx)
                    or torch.any(close_env_idx)
                ):
                    tn_env_idxs = dict()
                    for env_num, tn in enumerate(targ_names):
                        if tn not in tn_env_idxs:
                            tn_env_idxs[tn] = []
                        tn_env_idxs[tn].append(env_num)
                    for k, v in tn_env_idxs.items():
                        bool_env_idx = torch.zeros(uenv.num_envs, dtype=torch.bool)
                        bool_env_idx[v] = True
                        tn_env_idxs[k] = bool_env_idx

                # query appropriate policy and place in action
                def set_subtask_targ_policy_act(subtask_name, subtask_env_idx):
                    def run_policy(policy_fn, env_idx, target_name):
                        policy_action = policy_fn(recursive_slice(obs, env_idx))
                        if cfg.policy_key == "websocket_pi":
                            attach_websocket_pi_records(env_idx, subtask_name, target_name)
                        return policy_action

                    if (
                        cfg.policy_type == "rl_per_obj"
                        or subtask_name
                        in [
                            "open",
                            "close",
                        ]
                    ) and subtask_name != "navigate":
                        for tn, targ_env_idx in tn_env_idxs.items():
                            subtask_targ_env_idx = subtask_env_idx & targ_env_idx
                            if torch.any(subtask_targ_env_idx):
                                action[subtask_targ_env_idx] = run_policy(
                                    policies[subtask_name][tn],
                                    subtask_targ_env_idx,
                                    tn,
                                )
                    else:
                        action[subtask_env_idx] = run_policy(
                            policies[subtask_name]["all"],
                            subtask_env_idx,
                            "all",
                        )

                if torch.any(pick_env_idx):
                    set_subtask_targ_policy_act("pick", pick_env_idx)
                if torch.any(place_env_idx):
                    set_subtask_targ_policy_act("place", place_env_idx)
                if torch.any(navigate_env_idx):
                    set_subtask_targ_policy_act("navigate", navigate_env_idx)
                if torch.any(open_env_idx):
                    set_subtask_targ_policy_act("open", open_env_idx)
                if torch.any(close_env_idx):
                    set_subtask_targ_policy_act("close", close_env_idx)

                return action

    # -------------------------------------------------------------------------------------------------
    # RUN
    # -------------------------------------------------------------------------------------------------

    task_targ_names = set()
    for subtask_name in POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS["rl"][cfg.task]:
        task_targ_names.update(
            POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS["rl"][cfg.task][subtask_name]
        )

    eval_obs = to_tensor(
        eval_envs.reset(seed=cfg.seed)[0], device=device, dtype="float"
    )
    if cfg.websocket_pi_save_inference_trace and cfg.policy_key == "websocket_pi":
        websocket_pi_tcp_pose_history.append(current_tcp_pose_np())
        websocket_pi_base_pose_history.append(current_base_pose_np())
        websocket_pi_qpos_history.append(current_qpos_np())
    if cfg.policy_key == "websocket" and websocket_agent is not None:
        websocket_agent.reset(prompt=cfg.websocket_prompt or cfg.task)
    if cfg.policy_key == "websocket_pi" and websocket_pi_agent is not None:
        websocket_pi_agent.reset(prompt=cfg.websocket_pi_prompt or cfg.task)
    if cfg.policy_key == "websocket_pi_collect" and websocket_pi_collect_agent is not None:
        websocket_pi_collect_agent.reset(prompt=cfg.websocket_pi_prompt or cfg.task)
    if cfg.policy_key == "debug" and debug_agent is not None:
        debug_agent.reset()
    subtask_fail_counts = defaultdict(int)
    last_subtask_pointer = uenv.subtask_pointer.clone()
    pbar = tqdm(range(cfg.max_trajectories), total=cfg.max_trajectories)
    step_num = 0
    collect_restart_every = (
        int(cfg.websocket_pi_collect_restart_every_trajectories)
        if cfg.policy_key == "websocket_pi_collect"
        else 0
    )
    next_collect_restart = collect_restart_every if collect_restart_every > 0 else None
    collect_restart_count = 0

    def num_finished_trajectories() -> int:
        if cfg.save_trajectory:
            # NOTE (arth): eval_envs.env._env is bad, fix in wrappers instead (prob with get_attr func)
            return int(eval_envs.env._env.num_saved_trajectories)
        return int(len(eval_envs.return_queue))

    def check_done():
        return num_finished_trajectories() >= cfg.max_trajectories

    def update_pbar(step_num):
        if cfg.save_trajectory:
            diff = eval_envs.env._env.num_saved_trajectories - pbar.last_print_n
        else:
            diff = len(eval_envs.return_queue) - pbar.last_print_n

        if diff > 0:
            pbar.update(diff)

        pbar.set_description(f"{step_num=}")

    def update_fail_subtask_counts(done):
        if torch.any(done):
            subtask_nums = last_subtask_pointer[done]
            for fail_subtask, num_envs in zip(
                *np.unique(subtask_nums.cpu().numpy(), return_counts=True)
            ):
                subtask_fail_counts[fail_subtask] += num_envs
            with open(logger.exp_path / "subtask_fail_counts.json", "w+") as f:
                json.dump(
                    dict(
                        (str(k), int(subtask_fail_counts[k]))
                        for k in sorted(subtask_fail_counts.keys())
                    ),
                    f,
                )

    while not check_done():
        timer.end("other")
        last_subtask_pointer = uenv.subtask_pointer.clone()
        action = act(eval_obs)
        timer.end("sample")
        eval_obs, _, term, trunc, _ = eval_envs.step(action)
        timer.end("sim_sample")
        if cfg.websocket_pi_save_inference_trace and cfg.policy_key == "websocket_pi":
            websocket_pi_done_history.append((term | trunc).detach().cpu().numpy().copy())
            websocket_pi_tcp_pose_history.append(current_tcp_pose_np())
            websocket_pi_base_pose_history.append(current_base_pose_np())
            websocket_pi_qpos_history.append(current_qpos_np())
        if cfg.policy_key == "websocket_pi_collect" and websocket_pi_collect_agent is not None:
            websocket_pi_collect_agent.mark_episode_done(term | trunc)
        eval_obs = to_tensor(
            eval_obs,
            device=device,
            dtype="float",
        )
        update_pbar(step_num)
        update_fail_subtask_counts(term | trunc)
        if cfg.policy_key == "dp":
            if torch.any(term | trunc):
                dp_action_history.clear()
        if cfg.policy_key == "websocket" and websocket_agent is not None:
            if torch.any(term | trunc):
                websocket_agent.reset(prompt=cfg.websocket_prompt or cfg.task)
        if cfg.policy_key == "websocket_pi" and websocket_pi_agent is not None:
            if torch.any(term | trunc):
                websocket_pi_agent.reset(prompt=cfg.websocket_pi_prompt or cfg.task)
        if cfg.policy_key == "debug" and debug_agent is not None:
            if torch.any(term | trunc):
                debug_agent.reset()
        if (
            cfg.policy_key == "websocket_pi_collect"
            and websocket_pi_collect_agent is not None
            and next_collect_restart is not None
        ):
            completed = num_finished_trajectories()
            if completed >= next_collect_restart and completed < cfg.max_trajectories:
                collect_restart_count += 1
                print(
                    f"[websocket_pi_collect] restart #{collect_restart_count}: "
                    f"completed {completed}/{cfg.max_trajectories} trajectories"
                )
                eval_obs = to_tensor(
                    eval_envs.reset(
                        seed=cfg.seed + collect_restart_count,
                        options=dict(reconfigure=True),
                    )[0],
                    device=device,
                    dtype="float",
                )
                websocket_pi_collect_agent.reset(prompt=cfg.websocket_pi_prompt or cfg.task)
                last_subtask_pointer = uenv.subtask_pointer.clone()
                next_collect_restart += collect_restart_every
        step_num += 1

    if cfg.websocket_pi_save_inference_trace and cfg.policy_key == "websocket_pi":
        tcp_pose_history = (
            np.stack(websocket_pi_tcp_pose_history, axis=0)
            if websocket_pi_tcp_pose_history
            else np.empty((0, eval_envs.num_envs, 7), dtype=np.float32)
        )
        base_pose_history = (
            np.stack(websocket_pi_base_pose_history, axis=0)
            if websocket_pi_base_pose_history
            else np.empty((0, eval_envs.num_envs, 7), dtype=np.float32)
        )
        qpos_history = (
            np.stack(websocket_pi_qpos_history, axis=0)
            if websocket_pi_qpos_history
            else np.empty((0, eval_envs.num_envs, 0), dtype=np.float32)
        )
        done_history = (
            np.stack(websocket_pi_done_history, axis=0)
            if websocket_pi_done_history
            else np.empty((0, eval_envs.num_envs), dtype=bool)
        )
        for record in websocket_pi_trace_records:
            env_idx = record["env_idx"]
            # NOTE (alignment with training): training's `MshabTcpBaseToWorldActions` produces a
            # trajectory whose origin is the **base pose at chunk frame 0** (i.e. at the step when
            # inference was triggered = `record["step"]`). We keep the existing
            # ``start = record["step"] + 1`` slicing (first actual entry = TCP after action 0), but
            # express every TCP in that same chunk-start base frame so it can be compared
            # element-wise against ``pred_traj``.
            start = record["step"] + 1
            pred_traj = record.get("pred_traj")
            horizon = len(pred_traj) if pred_traj is not None else len(record["pred_actions"])
            end = min(start + horizon, len(tcp_pose_history))
            transition_stop = min(record["step"] + horizon, len(done_history))
            for transition_step in range(record["step"], transition_stop):
                if done_history[transition_step, env_idx]:
                    end = min(end, transition_step + 2)
                    break
            actual_world = tcp_pose_history[start:end, env_idx].copy()
            base_step = min(record["step"], max(len(base_pose_history) - 1, 0))
            if len(base_pose_history) > 0 and actual_world.size > 0:
                base_world_0 = base_pose_history[base_step, env_idx]
                record["actual_traj"] = _world_tcp_seq_to_chunk_frame(actual_world, base_world_0)
                record["chunk_base_pose_world"] = np.asarray(base_world_0, dtype=np.float32).copy()
            else:
                record["actual_traj"] = actual_world.astype(np.float32)
            if len(qpos_history) > 0:
                record["chunk_qpos"] = np.asarray(qpos_history[base_step, env_idx], dtype=np.float32).copy()
            # Keep the raw simulation-world trajectory as well, so downstream tools can re-derive
            # alignment against any other reference frame without re-running the eval.
            record["actual_traj_world"] = actual_world.astype(np.float32)

        trace_path = (
            Path(cfg.websocket_pi_inference_trace_path)
            if cfg.websocket_pi_inference_trace_path
            else logger.exp_path / "websocket_pi_inference_trace.pt"
        )
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "records": websocket_pi_trace_records,
                "tcp_pose_history": tcp_pose_history,
                "base_pose_history": base_pose_history,
                "qpos_history": qpos_history,
                "done_history": done_history,
                "action_buffer_size": cfg.websocket_pi_action_buffer_size,
            },
            trace_path,
        )
        print(f"Saved websocket_pi inference trace to {trace_path}")

    if cfg.policy_key == "websocket_pi_collect" and websocket_pi_collect_agent is not None:
        collect_path = (
            Path(cfg.websocket_pi_collect_export_path)
            if cfg.websocket_pi_collect_export_path
            else logger.exp_path / "websocket_pi_collect_data.h5"
        )
        websocket_pi_collect_agent.export_hdf5(
            collect_path,
            include_depth_dataset=cfg.websocket_pi_collect_include_depth_dataset,
        )
        print(f"Saved websocket_pi_collect data to {collect_path}")

    # -------------------------------------------------------------------------------------------------
    # PRINT/SAVE RESULTS
    # -------------------------------------------------------------------------------------------------

    if len(cfg.eval_env.extra_stat_keys):
        torch.save(
            eval_envs.extra_stats,
            logger.exp_path / "eval_extra_stat_keys.pt",
        )

    print(
        "subtask_fail_counts",
        dict((k, subtask_fail_counts[k]) for k in sorted(subtask_fail_counts.keys())),
    )

    results_logs = dict(
        num_trajs=len(eval_envs.return_queue),
        return_per_step=common.to_tensor(eval_envs.return_queue, device=device)
        .float()
        .mean()
        / eval_envs.max_episode_steps,
        success_once=common.to_tensor(eval_envs.success_once_queue, device=device)
        .float()
        .mean(),
        success_at_end=common.to_tensor(eval_envs.success_at_end_queue, device=device)
        .float()
        .mean(),
        len=common.to_tensor(eval_envs.length_queue, device=device).float().mean(),
    )
    time_logs = timer.get_time_logs(pbar.last_print_n * cfg.eval_env.max_episode_steps)
    print(
        "results",
        results_logs,
    )
    print("time", time_logs)
    print("total_time", timer.total_time_elapsed)

    with open(logger.exp_path / "output.txt", "w") as f:
        f.write("results\n" + str(results_logs) + "\n")
        f.write("time\n" + str(time_logs) + "\n")

    # -------------------------------------------------------------------------------------------------
    # CLOSE
    # -------------------------------------------------------------------------------------------------

    eval_envs.close()
    logger.close()


if __name__ == "__main__":
    PASSED_CONFIG_PATH = sys.argv[1]
    cfg = get_mshab_train_cfg(parse_cfg(default_cfg_path=PASSED_CONFIG_PATH))
    eval(cfg)
