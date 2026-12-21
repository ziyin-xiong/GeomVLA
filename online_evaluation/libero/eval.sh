#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

libero_root="${LIBERO_ROOT:-${REPO_ROOT}/third_party/LIBERO}"

# Task/eval arguments
# Evaluate one standard LIBERO suite; override with LIBERO_SUITE.
suites=("${LIBERO_SUITE:-libero_goal}")
task_order_index="${TASK_ORDER_INDEX:-0}"
task_id="${TASK_ID:--1}"
all_tasks="${ALL_TASKS:-true}"
num_eval="${NUM_EVAL:-50}"
max_steps="${MAX_STEPS:-600}"
img_h=224
img_w=224
seed="${SEED:-0}"

# Output
exp=LIBERO
checkpoint=${CHECKPOINT:-}
save_video="${SAVE_VIDEO:-false}"
video_fps="${VIDEO_FPS:-20}"
video_env_index="${VIDEO_ENV_INDEX:-0}"

# Model arguments (keep aligned with training)
model_type=geomvla_action_denoiser
prediction_len=10
num_history=1
custom_img_size=224
backbone=florence2
embedding_dim=912
num_attn_heads=16
num_vis_instr_attn_layers=3
num_shared_attn_layers=16
relative_action=true
rotation_format=axisangle
denoise_timesteps=5
denoise_model=rectified_flow
joint_num_layers=8
if [[ "${JOINT:-false}" == "true" ]]; then
    model_type=geomvla_joint_denoiser
    embedding_dim=800
    num_shared_attn_layers=4
fi

# Scene trajectory denoiser arguments
scene_trajectory_denoiser_config=${SCENE_TRAJECTORY_DENOISER_CONFIG:-${REPO_ROOT}/modeling/scene_trajectory_denoiser/configs/libero_florence2.yaml}
scene_trajectory_denoiser_checkpoint=${SCENE_TRAJECTORY_DENOISER_CHECKPOINT:-}

ngpus=1

if [[ -z "${checkpoint}" ]]; then
    echo "ERROR: set CHECKPOINT to a trained LIBERO policy checkpoint." >&2
    exit 1
fi
if [[ ! -f "${checkpoint}" ]]; then
    echo "ERROR: checkpoint not found: ${checkpoint}" >&2
    exit 1
fi
if [[ ! -d "${libero_root}" ]]; then
    echo "ERROR: LIBERO root not found: ${libero_root}" >&2
    echo "Install LIBERO under ${REPO_ROOT}/third_party/LIBERO or set LIBERO_ROOT." >&2
    exit 1
fi
if [[ ! -f "${scene_trajectory_denoiser_config}" ]]; then
    echo "ERROR: scene trajectory denoiser config not found: ${scene_trajectory_denoiser_config}" >&2
    exit 1
fi
if [[ -n "${scene_trajectory_denoiser_checkpoint}" && "${scene_trajectory_denoiser_checkpoint}" != "None" && ! -f "${scene_trajectory_denoiser_checkpoint}" ]]; then
    echo "ERROR: scene trajectory denoiser checkpoint not found: ${scene_trajectory_denoiser_checkpoint}" >&2
    exit 1
fi

for benchmark in "${suites[@]}"; do
    output_file=eval_logs/$exp/$(basename "$(dirname "$checkpoint")")/seed$seed/$benchmark/eval.json
    video_dir=eval_logs/$exp/videos/seed$seed/$benchmark
    echo "[eval] Starting benchmark=$benchmark num_eval=$num_eval all_tasks=$all_tasks"

    torchrun --nproc_per_node $ngpus --master_port $((20000 + RANDOM % 20000)) \
        online_evaluation/libero/evaluate_policy.py \
        --libero_root "$libero_root" \
        --checkpoint "$checkpoint" \
        --benchmark "$benchmark" \
        --task_order_index "$task_order_index" \
        --task_id "$task_id" \
        --all_tasks "$all_tasks" \
        --num_eval "$num_eval" \
        --max_steps "$max_steps" \
        --img_h "$img_h" \
        --img_w "$img_w" \
        --seed "$seed" \
        --output_file "$output_file" \
        --save_video "$save_video" \
        --video_dir "$video_dir" \
        --video_fps "$video_fps" \
        --video_env_index "$video_env_index" \
        --model_type "$model_type" \
        --prediction_len "$prediction_len" \
        --num_history "$num_history" \
        --custom_img_size "$custom_img_size" \
        --backbone "$backbone" \
        --embedding_dim "$embedding_dim" \
        --num_attn_heads "$num_attn_heads" \
        --num_vis_instr_attn_layers "$num_vis_instr_attn_layers" \
        --num_shared_attn_layers "$num_shared_attn_layers" \
        --relative_action "$relative_action" \
        --rotation_format "$rotation_format" \
        --denoise_timesteps "$denoise_timesteps" \
        --denoise_model "$denoise_model" \
        --scene_trajectory_denoiser_config "$scene_trajectory_denoiser_config" \
        --scene_trajectory_denoiser_checkpoint "$scene_trajectory_denoiser_checkpoint" \
        --joint_num_layers "$joint_num_layers"
done
