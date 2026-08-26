#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CHECKPOINT="${CHECKPOINT:-outputs/checkpoints/dp_libero10_v3_filtered_best_sr94_step095000/pretrained_model}"
REFERENCE_LENGTH_ROOT="${REFERENCE_LENGTH_ROOT:-outputs/datasets/libero10_1000_train}"
RAW_ROOT="${RAW_ROOT:-outputs/datasets/libero10_100_rollout_absolute_official}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/datasets/libero10_100_official}"
FINAL_ROOT="${FINAL_ROOT:-outputs/datasets/libero10_100_eval_official}"
EPISODES_PER_TASK="${EPISODES_PER_TASK:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
START_SEED="${START_SEED:-100000}"
MAX_ATTEMPTS_PER_TASK="${MAX_ATTEMPTS_PER_TASK:-50}"
UPLOAD="${UPLOAD:-false}"
TOTAL_EPISODES=$((10 * EPISODES_PER_TASK))
EVAL_EPISODE_IDS="$(seq -s, 0 $((TOTAL_EPISODES - 1)))"

if (( EPISODES_PER_TASK <= 0 || EPISODES_PER_TASK >= 50 )); then
  echo "EPISODES_PER_TASK must be in 1..49; got ${EPISODES_PER_TASK}." >&2
  exit 2
fi
if (( MAX_ATTEMPTS_PER_TASK > 50 )); then
  echo "MAX_ATTEMPTS_PER_TASK cannot exceed the 50 official states; got ${MAX_ATTEMPTS_PER_TASK}." >&2
  exit 2
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${REPO_ROOT}/.uv-cache}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export LIBERO_ASSETS_PATH="${LIBERO_ASSETS_PATH:-${REPO_ROOT}/.cache/libero/assets}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

collector_args=(
  --checkpoint "${CHECKPOINT}"
  --output-root "${RAW_ROOT}"
  --output-repo-id local/libero10_100_rollout_absolute_official
  --reference-length-root "${REFERENCE_LENGTH_ROOT}"
  --init-state-mode official_pruned
  --start-init-state-id 0
  --official-init-state-count 50
  --episodes-per-task "${EPISODES_PER_TASK}"
  --max-attempts-per-task "${MAX_ATTEMPTS_PER_TASK}"
  --batch-size "${BATCH_SIZE}"
  --start-seed "${START_SEED}"
)
if [[ -n "${MIN_TRAJECTORY_STEPS:-}" ]]; then
  collector_args+=(--min-trajectory-steps "${MIN_TRAJECTORY_STEPS}")
fi
if [[ -n "${MAX_TRAJECTORY_STEPS:-}" ]]; then
  collector_args+=(--max-trajectory-steps "${MAX_TRAJECTORY_STEPS}")
fi

uv run python scripts/data_collect/collect_libero10_dp_rollouts.py "${collector_args[@]}"

uv run python scripts/libero/data/convert_libero_absolute_to_mam.py \
  --input-root "${RAW_ROOT}" \
  --input-repo-id local/libero10_100_rollout_absolute_official \
  --output-root "${OUTPUT_BASE}" \
  --output-repo-id local/libero10_100_official \
  --eval-output-root "${FINAL_ROOT}" \
  --eval-output-repo-id local/libero10_100_eval_official \
  --eval-episode-ids "${EVAL_EPISODE_IDS}" \
  --eval-per-task "${EPISODES_PER_TASK}" \
  --only-split eval \
  --eval-mask-types random_mask \
  --retain-ratio 0.2

uv run python scripts/data_collect/validate_libero10_mam_eval.py \
  --root "${FINAL_ROOT}" \
  --repo-id local/libero10_100_eval_official \
  --episodes-per-task "${EPISODES_PER_TASK}" \
  --protocol official_pruned

if [[ "${UPLOAD}" == "true" ]]; then
  HF_HOME="${UPLOAD_HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}" \
    HF_HUB_OFFLINE=0 uv run python scripts/data_collect/upload_libero10_100_eval.py \
    --root "${FINAL_ROOT}" \
    --repo-id hebu2024/libero10_mam \
    --path-in-repo libero10_100_eval_official \
    --commit-message "Add official LIBERO-10 successful DP rollouts for fixed MAM evaluation"
elif [[ "${UPLOAD}" != "false" ]]; then
  echo "UPLOAD must be true or false, got: ${UPLOAD}" >&2
  exit 2
fi
