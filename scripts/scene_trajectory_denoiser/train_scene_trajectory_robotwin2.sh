#!/usr/bin/env bash
set -euo pipefail

# Portable RoboTwin2 scene-trajectory denoiser training.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-online}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export GEOMVLA_FLASH_ATTN_DETERMINISTIC="${GEOMVLA_FLASH_ATTN_DETERMINISTIC:-1}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/modeling/scene_trajectory_denoiser/configs/robotwin2_florence2.yaml}"
RESUME_CKPT="${RESUME_CKPT:-${CHECKPOINT:-}}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Config not found: ${CONFIG_PATH}" >&2
  exit 1
fi
if [[ -n "${RESUME_CKPT}" && "${RESUME_CKPT}" != "None" && ! -f "${RESUME_CKPT}" ]]; then
  echo "Checkpoint not found: ${RESUME_CKPT}" >&2
  exit 1
fi

ARGS=(--config "${CONFIG_PATH}")
if [[ -n "${RESUME_CKPT}" && "${RESUME_CKPT}" != "None" ]]; then
  ARGS+=(--resume "${RESUME_CKPT}")
fi
[[ -n "${TRAIN_ZARR:-}" ]] && ARGS+=(--train-zarr "${TRAIN_ZARR}")
[[ -n "${VAL_ZARR:-}" ]] && ARGS+=(--val-zarr "${VAL_ZARR}")
[[ -n "${TRAIN_INSTRUCTIONS:-}" ]] && ARGS+=(--train-instructions "${TRAIN_INSTRUCTIONS}")
[[ -n "${VAL_INSTRUCTIONS:-}" ]] && ARGS+=(--val-instructions "${VAL_INSTRUCTIONS}")
[[ -n "${NORMALIZATION_STATS:-}" ]] && ARGS+=(--normalization-stats "${NORMALIZATION_STATS}")
[[ -n "${OUTPUT_DIR:-}" ]] && ARGS+=(--output-dir "${OUTPUT_DIR}")
[[ -n "${BATCH_SIZE:-}" ]] && ARGS+=(--batch-size "${BATCH_SIZE}")
[[ -n "${NUM_WORKERS:-}" ]] && ARGS+=(--num-workers "${NUM_WORKERS}")
[[ -n "${TRAIN_ITERS:-}" ]] && ARGS+=(--train-iters "${TRAIN_ITERS}")

ngpus="${NGPUS:-1}"
master_port="${MASTER_PORT:-$((10000 + RANDOM % 50000))}"

echo "[robotwin2 scene] config=${CONFIG_PATH}"
echo "[robotwin2 scene] resume=${RESUME_CKPT:-<scratch>}"

torchrun --nproc_per_node "${ngpus}" --master_port "${master_port}" \
  -m modeling.scene_trajectory_denoiser.train "${ARGS[@]}" "$@"
