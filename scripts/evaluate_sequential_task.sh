#!/usr/bin/bash

#############################################
# Changed
########################################

SEED=42

TASK=set_table
SUBTASK=pick
SPLIT=train
OBJ=013_apple

record_video=True
record_video_source="all"
info_on_video=False
save_trajectory=False
max_trajectories=315
policy_type=websocket_pi_collect
control_mode=pd_joint_delta_pos
websocket_pi_save_inference_trace=True
websocket_pi_inference_trace_path=""
websocket_pi_collect_export_path=""
websocket_pi_collect_rgb_key="fetch_head_rgb"
websocket_pi_collect_depth_key="fetch_head_depth"
websocket_pi_collect_include_depth_dataset=True
websocket_pi_collect_action_noise_std=0.01
websocket_pi_collect_action_noise_clip=-1.0
websocket_pi_collect_restart_every_trajectories=63

continuous_task=True

if [[ $policy_type == "bc" ]]; then
        CAT_STATE=True
else
        CAT_STATE=False
fi

#############################################

#############################################
# Unchanged
########################################
WORKSPACE="mshab_exps"
GROUP=eval_seq_task-rcad-$TASK-$SUBTASK
EXP_NAME="eval_seq_task/$TASK/$SUBTASK/$SPLIT/$OBJ/$policy_type"
# shellcheck disable=SC2001
PROJECT_NAME="MS-HAB-RCAD-$(echo $SUBTASK | sed 's/\b\(.\)/\u\1/g')-$TASK-sac"
if [[ -z "${MS_ASSET_DIR}" ]]; then
    MS_ASSET_DIR="/data/user/wzhang834/users/vick/datasets/mshab/replica"
fi


WANDB=False
TENSORBOARD=True

#############################################

#############################################
# Dependent on Above
########################################

if [[ $SUBTASK == "sequential" ]]; then

        # env id
        ENV_ID="SequentialTask-v0"

        # num envs
        if [[ $record_video == "True" ]]; then
                if [[ $SPLIT == "train" ]]; then
                        NUM_ENVS=63
                else
                        NUM_ENVS=21
                fi
        else
                NUM_ENVS=252
        fi

        # horizon
        # NOTE (arth): in practice, the actual max_episode_steps is often not needed for successful runs
        #       but for truly fair evaluation, we must simulate the whole episode
        #       if less-accurate evaluation is acceptable, set continuous_task=False and/or reduce max_episode_steps
        if [[ $TASK == "tidy_house" ]]; then
                MAX_EPISODE_STEPS=$((200*10 + 500*10))
        elif [[ $TASK == "prepare_groceries" ]]; then
                MAX_EPISODE_STEPS=$((200*6 + 500*6))
        else
                MAX_EPISODE_STEPS=$((200*8 + 500*8))
        fi

        # extra args
        extra_args=(
                "eval_env.env_kwargs.task_cfgs.navigate.ignore_arm_checkers=True"
        )
else
        
        # env id
        # shellcheck disable=SC2001
        ENV_ID="$(echo $SUBTASK | sed 's/\b\(.\)/\u\1/g')SubtaskTrain-v0"

        # num envs
        if [[ $record_video == "True" ]]; then
                if [[ $SPLIT == "train" ]]; then
                        NUM_ENVS=63
                else
                        NUM_ENVS=21
                fi
        else
                NUM_ENVS=252
        fi

        # horizon
        if [[ $SUBTASK == "navigate" ]]; then
                MAX_EPISODE_STEPS=1000
        else
                MAX_EPISODE_STEPS=200
        fi

        # extra args
        # shellcheck disable=SC2089
        spawn_data_fp="$MS_ASSET_DIR/scene_datasets/replica_cad_dataset/rearrange/spawn_data/$TASK/$SUBTASK/$SPLIT/spawn_data.pt"
        if [[ $SUBTASK == "pick" ]]; then
                extra_stat_keys='<list>success, subtask_type, is_grasped, robot_target_pairwise_force, robot_force, robot_cumulative_force</list>'
        elif [[ $SUBTASK == "place" ]]; then
                extra_stat_keys='<list>success, subtask_type, is_grasped, obj_at_goal, robot_force, robot_cumulative_force</list>'
        elif [[ $SUBTASK == "open" ]]; then
                extra_stat_keys='<list>success, subtask_type, articulation_open, robot_target_pairwise_force, robot_force, robot_cumulative_force, handle_active_joint_qpos, handle_active_joint_qmax, handle_active_joint_qmin</list>'
        elif [[ $SUBTASK == "close" ]]; then
                extra_stat_keys='<list>success, subtask_type, articulation_closed, robot_target_pairwise_force, robot_force, robot_cumulative_force, handle_active_joint_qpos, handle_active_joint_qmax, handle_active_joint_qmin</list>'
        fi
        extra_args+=(
                "eval_env.spawn_data_fp=\"$spawn_data_fp\""
                "eval_env.extra_stat_keys=\"$extra_stat_keys\""
        )
fi

if [[ -n "$websocket_pi_inference_trace_path" ]]; then
        extra_args+=(
                "websocket_pi_inference_trace_path=\"$websocket_pi_inference_trace_path\""
        )
fi
if [[ -n "$websocket_pi_collect_export_path" ]]; then
        extra_args+=(
                "websocket_pi_collect_export_path=\"$websocket_pi_collect_export_path\""
        )
fi


if [[ $policy_type == "bc" ]]; then
        FRAME_STACK=1
        STACK=null
elif [[ $policy_type == "dp" ]]; then
        FRAME_STACK=null
        STACK=2
elif [[ $policy_type == "websocket_pi" ]]; then
        FRAME_STACK=1
        STACK=null
        NUM_ENVS=20
elif [[ $policy_type == "websocket_pi_collect" ]]; then
        FRAME_STACK=1
        STACK=null
        NUM_ENVS=63
elif [[ $policy_type == "debug" ]]; then
        FRAME_STACK=1
        STACK=null
        NUM_ENVS=20  # debug requires single env (reads from npy, one action at a time)
else
        FRAME_STACK=3
        STACK=null
fi

#############################################

SAPIEN_NO_DISPLAY=1 python -m mshab.evaluate configs/evaluate.yml \
        seed=$SEED \
        task=$TASK \
        save_trajectory=$save_trajectory \
        max_trajectories=$max_trajectories \
        policy_type=$policy_type \
        websocket_pi_save_inference_trace=$websocket_pi_save_inference_trace \
        websocket_pi_collect_rgb_key="$websocket_pi_collect_rgb_key" \
        websocket_pi_collect_depth_key="$websocket_pi_collect_depth_key" \
        websocket_pi_collect_include_depth_dataset=$websocket_pi_collect_include_depth_dataset \
        websocket_pi_collect_action_noise_std=$websocket_pi_collect_action_noise_std \
        websocket_pi_collect_action_noise_clip=$websocket_pi_collect_action_noise_clip \
        websocket_pi_collect_restart_every_trajectories=$websocket_pi_collect_restart_every_trajectories \
        eval_env.env_id="$ENV_ID" \
        eval_env.task_plan_fp="$MS_ASSET_DIR/scene_datasets/replica_cad_dataset/rearrange/task_plans/$TASK/$SUBTASK/$SPLIT/$OBJ.json" \
        eval_env.cat_state=$CAT_STATE \
        \
        eval_env.make_env="True" \
        \
        eval_env.num_envs=$NUM_ENVS \
        eval_env.frame_stack=$FRAME_STACK \
        eval_env.stack=$STACK \
        \
        eval_env.max_episode_steps=$MAX_EPISODE_STEPS \
        eval_env.continuous_task=$continuous_task \
        eval_env.control_mode=$control_mode \
        \
        eval_env.record_video="$record_video" \
        eval_env.record_video_source="$record_video_source" \
        eval_env.info_on_video="$info_on_video" \
        eval_env.save_video_freq=1 \
        eval_env.obs_mode="rgbd" \
        \
        logger.best_stats_cfg="{eval/success_once: 1, eval/return_per_step: 1}" \
        logger.wandb="$WANDB" \
        logger.tensorboard="$TENSORBOARD" \
        logger.project_name="$PROJECT_NAME" \
        logger.workspace="$WORKSPACE" \
        logger.clear_out="False" \
        logger.wandb_cfg.group="$GROUP" \
        logger.exp_name="$EXP_NAME" \
        "${extra_args[@]}" \
        ckpt_path="/data/user/zyang736/lingbot-va/mshab/mshab_exps/PickSubtaskTrain-v0/set_table-rcad-bc-pick/bc-pick-all-local-trajs_per_obj=500/models/best_eval_success_once_ckpt.pt"
        # NOTE (arth): one can set easier/harder task conditions as below
        # eval_env.env_kwargs.task_cfgs.pick="{robot_cumulative_force_limit: 100000000}" \
        # eval_env.env_kwargs.task_cfgs.place="{goal_type: zone, robot_cumulative_force_limit: 100000000}" \
        # eval_env.env_kwargs.task_cfgs.navigate="{ignore_arm_checkers: True}" \
        # eval_env.env_kwargs.task_cfgs.open="{robot_cumulative_force_limit: 100000000}" \
        # eval_env.env_kwargs.task_cfgs.close="{robot_cumulative_force_limit: 100000000}"
