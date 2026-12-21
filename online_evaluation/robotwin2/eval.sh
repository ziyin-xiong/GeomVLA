#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   CHECKPOINT=/path/to/robotwin2_policy.pth bash online_evaluation/robotwin2/eval.sh [split] [gpu] [seed] [tasks] [save_video]
#     split:      easy|hard|both (default: both)
#     gpu:        GPU id (default: 0)
#     seed:       evaluation seed (default: 0)
#     tasks:      comma-separated task names or "all" (default: all)
#     save_video: True|False (default: False)
# Optional env: ROBOTWIN_ROOT, TEST_NUM (default: 50), SUMMARY_DIR,
#   JOINT=true for a joint-angle denoiser checkpoint (scripts/robotwin2/train_joint.sh).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"

SPLIT="${1:-both}"
GPU_ID="${2:-0}"
SEED="${3:-0}"
TASK_SELECTOR="${4:-all}"
SAVE_VIDEO="${5:-False}"
TEST_NUM="${TEST_NUM:-50}"
CHECKPOINT="${CHECKPOINT:-}"
MODEL_TYPE=geomvla_action_denoiser
if [[ "${JOINT:-false}" == "true" ]]; then
  MODEL_TYPE=geomvla_joint_denoiser
fi

if [[ -z "${CHECKPOINT}" || ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: set CHECKPOINT to a trained RoboTwin2 policy checkpoint (got '${CHECKPOINT}')." >&2
  exit 1
fi
if [[ ! -d "${ROBOTWIN_ROOT}" ]]; then
  echo "ERROR: RoboTwin root not found: ${ROBOTWIN_ROOT}" >&2
  echo "Run online_evaluation/robotwin2/setup_robotwin.sh or set ROBOTWIN_ROOT." >&2
  exit 1
fi
CHECKPOINT="$(cd "$(dirname "${CHECKPOINT}")" && pwd)/$(basename "${CHECKPOINT}")"
CHECKPOINT_ALIAS="$(basename "$(dirname "${CHECKPOINT}")")"

case "${SPLIT}" in
  easy|clean) SPLITS=(clean) ;;
  hard|randomized) SPLITS=(randomized) ;;
  both) SPLITS=(clean randomized) ;;
  *) echo "ERROR: split must be easy, hard or both, got: ${SPLIT}" >&2; exit 1 ;;
esac

if [[ "${TASK_SELECTOR}" == "all" ]]; then
  mapfile -t TASKS < <(
    find "${ROBOTWIN_ROOT}/envs" -maxdepth 1 -type f -name '*.py' \
      ! -name '__init__.py' ! -name '_*.py' -printf '%f\n' | sed 's/\.py$//' | sort
  )
else
  IFS=',' read -r -a TASKS <<< "${TASK_SELECTOR}"
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
SUMMARY_DIR="${SUMMARY_DIR:-${REPO_ROOT}/eval_logs/robotwin2/${CHECKPOINT_ALIAS}/seed${SEED}/$(date +%Y%m%d_%H%M%S)}"
SUMMARY_CSV="${SUMMARY_DIR}/success_rates.csv"
mkdir -p "${SUMMARY_DIR}"
echo "split,task,successes,rollouts,success_rate" > "${SUMMARY_CSV}"

echo "[eval] checkpoint=${CHECKPOINT}"
echo "[eval] splits=${SPLITS[*]} tasks=${#TASKS[@]} episodes_per_task=${TEST_NUM} seed=${SEED}"
echo "[eval] summary=${SUMMARY_DIR}"

cd "${ROBOTWIN_ROOT}"
FAILED=()
for split in "${SPLITS[@]}"; do
  for task_name in "${TASKS[@]}"; do
    log_file="${SUMMARY_DIR}/${split}_${task_name}.log"
    PYTHONWARNINGS=ignore::UserWarning \
    python script/eval_policy.py --config "${SCRIPT_DIR}/deploy_policy.yml" \
      --overrides \
      --task_name "${task_name}" \
      --task_config "geomvla_${split}" \
      --ckpt_setting "${CHECKPOINT_ALIAS}" \
      --seed "${SEED}" \
      --test_num "${TEST_NUM}" \
      --eval_video_log "${SAVE_VIDEO}" \
      --checkpoint "${CHECKPOINT}" \
      --model_type "${MODEL_TYPE}" \
      2>&1 | tee "${log_file}"

    result_file="$(sed -n 's/^Data has been saved to //p' "${log_file}" | tail -n 1)"
    [[ -z "${result_file}" || "${result_file}" == /* ]] || result_file="${ROBOTWIN_ROOT}/${result_file}"
    rate=""
    [[ -f "${result_file}" ]] && rate="$(tail -n 1 "${result_file}" | tr -d '[:space:]')"
    if [[ -z "${rate}" ]]; then
      FAILED+=("${split}/${task_name}")
      continue
    fi
    successes="$(awk -v r="${rate}" -v n="${TEST_NUM}" 'BEGIN { printf "%d", r * n + 0.5 }')"
    echo "${split},${task_name},${successes},${TEST_NUM},${rate}" >> "${SUMMARY_CSV}"
  done
done

awk -F, 'NR > 1 { s[$1] += $3; n[$1] += $4 }
  END { for (k in s) printf "%s_success_rate=%d/%d %.6f\n", k, s[k], n[k], s[k] / n[k] }' \
  "${SUMMARY_CSV}" | sort | tee "${SUMMARY_DIR}/summary.txt"

if [[ "${#FAILED[@]}" -gt 0 ]]; then
  echo "ERROR: no success rate was produced for: ${FAILED[*]} (see logs in ${SUMMARY_DIR})" >&2
  exit 1
fi
