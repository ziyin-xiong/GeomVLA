#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"
export CALVIN_ROOT="${CALVIN_ROOT:-${REPO_ROOT}/third_party/calvin}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

checkpoint="${CHECKPOINT:-}"
seed="${SEED:-0}"
save_video="${SAVE_VIDEO:-false}"
base_log_dir="${BASE_LOG_DIR:-eval_logs/CALVIN/$(basename "$(dirname "${checkpoint}")")/seed${seed}}"

# Model arguments (keep aligned with training)
model_type=geomvla_action_denoiser
pred_len=10
custom_img_size=224
backbone=florence2
embedding_dim=960
num_attn_heads=16
num_vis_instr_attn_layers=3
num_shared_attn_layers=16
relative_action=true
rotation_format=euler
denoise_timesteps=5
denoise_model=rectified_flow
scene_trajectory_denoiser_config="${REPO_ROOT}/modeling/scene_trajectory_denoiser/configs/calvin_florence2.yaml"
if [[ "${JOINT:-false}" == "true" ]]; then
    # Joint-angle denoiser from scripts/calvin/train_joint.sh
    model_type=geomvla_joint_denoiser
    embedding_dim=800
    num_shared_attn_layers=4
fi

if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
    echo "ERROR: set CHECKPOINT to a trained CALVIN policy checkpoint (got '${checkpoint}')." >&2
    exit 1
fi
if [[ ! -d "${CALVIN_ROOT}" ]]; then
    echo "ERROR: CALVIN root not found: ${CALVIN_ROOT}" >&2
    echo "Install CALVIN under ${REPO_ROOT}/third_party/calvin or set CALVIN_ROOT." >&2
    exit 1
fi

echo "[eval] checkpoint=${checkpoint}"
echo "[eval] log_dir=${base_log_dir}"

torchrun --nproc_per_node 1 --master_port "$((10000 + RANDOM % 50000))" \
    online_evaluation/calvin/evaluate_policy.py \
    --checkpoint "${checkpoint}" \
    --seed "${seed}" \
    --base_log_dir "${base_log_dir}" \
    --save_video "${save_video}" \
    --model_type "${model_type}" \
    --pred_len "${pred_len}" \
    --custom_img_size "${custom_img_size}" \
    --backbone "${backbone}" \
    --embedding_dim "${embedding_dim}" \
    --num_attn_heads "${num_attn_heads}" \
    --num_vis_instr_attn_layers "${num_vis_instr_attn_layers}" \
    --num_shared_attn_layers "${num_shared_attn_layers}" \
    --relative_action "${relative_action}" \
    --rotation_format "${rotation_format}" \
    --denoise_timesteps "${denoise_timesteps}" \
    --denoise_model "${denoise_model}" \
    --scene_trajectory_denoiser_config "${scene_trajectory_denoiser_config}"
