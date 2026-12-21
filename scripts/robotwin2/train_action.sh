#!/usr/bin/env bash
set -euo pipefail

# Portable RoboTwin2 action-denoiser training.
# Override paths/hyperparameters with environment variables before running.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-online}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

train_data_dir="${TRAIN_DATA_DIR:-${REPO_ROOT}/data/robotwin2_zarr/train.zarr}"
eval_data_dir="${EVAL_DATA_DIR:-${REPO_ROOT}/data/robotwin2_zarr/val.zarr}"
train_instructions="${TRAIN_INSTRUCTIONS:-${REPO_ROOT}/instructions/robotwin2/instructions_full.json}"
val_instructions="${VAL_INSTRUCTIONS:-${REPO_ROOT}/instructions/robotwin2/instructions_full.json}"

dataset=RoboTwin2
seed="${SEED:-0}"
num_workers="${NUM_WORKERS:-4}"
memory_limit="${MEMORY_LIMIT:-6}"
B="${BATCH_SIZE:-8}"
B_val="${BATCH_SIZE_VAL:-8}"
chunk_size="${CHUNK_SIZE:-8}"

val_freq="${VAL_FREQ:-10000}"
lr="${LR:-4e-5}"
lr_scheduler="${LR_SCHEDULER:-tristage}"
wd="${WEIGHT_DECAY:-0.05}"
train_iters="${TRAIN_ITERS:-500000}"
use_compile="${USE_COMPILE:-false}"
use_ema="${USE_EMA:-false}"

model_type=geomvla_action_denoiser
bimanual=true
keypose_only="${KEYPOSE_ONLY:-false}"
custom_img_size="${CUSTOM_IMG_SIZE:-224}"

backbone=florence2

C="${EMBEDDING_DIM:-1024}"
num_attn_heads="${NUM_ATTN_HEADS:-16}"
num_vis_instr_attn_layers="${NUM_VIS_INSTR_ATTN_LAYERS:-3}"
num_history="${NUM_HISTORY:-1}"
num_shared_attn_layers="${NUM_SHARED_ATTN_LAYERS:-16}"

workspace_normalizer_buffer="${WORKSPACE_NORMALIZER_BUFFER:-0.0}"
rotation_format=quat_wxyz
relative_action=true
denoise_timesteps="${DENOISE_TIMESTEPS:-5}"
denoise_model="${DENOISE_MODEL:-rectified_flow}"

scene_trajectory_denoiser_config="${SCENE_TRAJECTORY_DENOISER_CONFIG:-${REPO_ROOT}/modeling/scene_trajectory_denoiser/configs/robotwin2_florence2.yaml}"
scene_trajectory_denoiser_checkpoint="${SCENE_TRAJECTORY_DENOISER_CHECKPOINT:-}"

mode=action
joint_args=()
if [[ "${JOINT:-false}" == "true" ]]; then
    mode=joint
    model_type=geomvla_joint_denoiser
    dataset=RoboTwin2Joint
    train_data_dir="${TRAIN_DATA_DIR:-${REPO_ROOT}/data/robotwin2_joint_zarr/train.zarr}"
    eval_data_dir="${EVAL_DATA_DIR:-${REPO_ROOT}/data/robotwin2_joint_zarr/val.zarr}"
    C="${EMBEDDING_DIM:-800}"
    num_shared_attn_layers="${NUM_SHARED_ATTN_LAYERS:-4}"
    val_freq="${VAL_FREQ:-5000}"
    train_iters="${TRAIN_ITERS:-200000}"
    joint_args=(--joint_action_dim 6 --joint_num_layers "${JOINT_NUM_LAYERS:-12}")
fi

base_log_dir="${BASE_LOG_DIR:-${REPO_ROOT}/train_logs}"
main_dir=robotwin2
run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
run_log_dir="${RUN_LOG_DIR:-${model_type}-${dataset}-C${C}-B${B}-lr${lr}-${lr_scheduler}-H${num_history}-${denoise_model}-${backbone}-seed${seed}-${run_id}}"
checkpoint="${CHECKPOINT:-}"
if [[ "${checkpoint}" == "None" ]]; then
  checkpoint=""
fi

for required_path in "${train_data_dir}" "${eval_data_dir}" "${train_instructions}" "${val_instructions}" "${scene_trajectory_denoiser_config}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 1
  fi
done
if [[ -n "${checkpoint}" && ! -f "${checkpoint}" ]]; then
  echo "Checkpoint not found: ${checkpoint}" >&2
  exit 1
fi
if [[ -n "${scene_trajectory_denoiser_checkpoint}" && "${scene_trajectory_denoiser_checkpoint}" != "None" && ! -f "${scene_trajectory_denoiser_checkpoint}" ]]; then
  echo "Scene-trajectory checkpoint not found: ${scene_trajectory_denoiser_checkpoint}" >&2
  exit 1
fi
if [[ -z "${checkpoint}" && -z "${scene_trajectory_denoiser_checkpoint}" ]]; then
  echo "Set SCENE_TRAJECTORY_DENOISER_CHECKPOINT when starting action training from scratch." >&2
  exit 1
fi

ngpus="${NGPUS:-1}"
master_port="${MASTER_PORT:-$((10000 + RANDOM % 50000))}"

echo "[robotwin2 ${mode}] train=${train_data_dir}"
echo "[robotwin2 ${mode}] val=${eval_data_dir}"
echo "[robotwin2 ${mode}] output=${base_log_dir}/${main_dir}/${run_log_dir}"
echo "[robotwin2 ${mode}] checkpoint=${checkpoint:-<scratch>}"

torchrun --nproc_per_node "${ngpus}" --master_port "${master_port}" \
    "${REPO_ROOT}/main.py" \
    --train_data_dir "${train_data_dir}" \
    --eval_data_dir "${eval_data_dir}" \
    --train_instructions "${train_instructions}" \
    --val_instructions "${val_instructions}" \
    --dataset "${dataset}" \
    --seed "${seed}" \
    --num_workers "${num_workers}" \
    --memory_limit "${memory_limit}" \
    --batch_size "${B}" \
    --batch_size_val "${B_val}" \
    --chunk_size "${chunk_size}" \
    --base_log_dir "${base_log_dir}" \
    --exp_log_dir "${main_dir}" \
    --run_log_dir "${run_log_dir}" \
    --checkpoint "${checkpoint}" \
    --val_freq "${val_freq}" \
    --lr "${lr}" \
    --lr_scheduler "${lr_scheduler}" \
    --wd "${wd}" \
    --train_iters "${train_iters}" \
    --use_compile "${use_compile}" \
    --use_ema "${use_ema}" \
    --model_type "${model_type}" \
    --bimanual "${bimanual}" \
    --keypose_only "${keypose_only}" \
    --custom_img_size "${custom_img_size}" \
    --backbone "${backbone}" \
    --embedding_dim "${C}" \
    --num_attn_heads "${num_attn_heads}" \
    --num_vis_instr_attn_layers "${num_vis_instr_attn_layers}" \
    --num_history "${num_history}" \
    --num_shared_attn_layers "${num_shared_attn_layers}" \
    --workspace_normalizer_buffer "${workspace_normalizer_buffer}" \
    --relative_action "${relative_action}" \
    --rotation_format "${rotation_format}" \
    --denoise_timesteps "${denoise_timesteps}" \
    --denoise_model "${denoise_model}" \
    --scene_trajectory_denoiser_config "${scene_trajectory_denoiser_config}" \
    --scene_trajectory_denoiser_checkpoint "${scene_trajectory_denoiser_checkpoint}" \
    "${joint_args[@]}"
