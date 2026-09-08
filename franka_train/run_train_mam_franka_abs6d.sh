#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill-abs6d}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RAW_DEMO_H5="${RAW_DEMO_H5:-franka_train/data/franka_real.h5}"
DEMO_PATH="${DEMO_PATH:-franka_train/data/franka_real_abs6d_train.h5}"
RUN_PREPROCESS="${RUN_PREPROCESS:-auto}"
OVERWRITE_PREPROCESS="${OVERWRITE_PREPROCESS:-false}"
MASK_TYPE="${MASK_TYPE:-pose_motion_planning}"
RETAIN_RATIO="${RETAIN_RATIO:-0.2}"
MASK_INCLUDE_ENDPOINTS="${MASK_INCLUDE_ENDPOINTS:-false}"

case "$RUN_PREPROCESS" in true|false|auto) ;; *) echo "ERROR: RUN_PREPROCESS must be true, false, or auto" >&2; exit 1 ;; esac
case "$MASK_INCLUDE_ENDPOINTS" in true|false) ;; *) echo "ERROR: MASK_INCLUDE_ENDPOINTS must be true or false" >&2; exit 1 ;; esac
case "$MASK_TYPE" in
  none|full|orientation|pose_AnyGrasp|pose_motion_planning|3D_points|local_planner) ;;
  *) echo "ERROR: abs6d requires complete xyz/rotation mask groups: ${MASK_TYPE}" >&2; exit 1 ;;
esac
if [[ "$MASK_INCLUDE_ENDPOINTS" == true ]]; then
  case "$MASK_TYPE" in
    orientation|pose_motion_planning|3D_points) ;;
    *) echo "ERROR: MASK_INCLUDE_ENDPOINTS is unsupported for ${MASK_TYPE}" >&2; exit 1 ;;
  esac
fi
if [[ "${DEMO_PATH,,}" != *abs6d* ]]; then
  echo "ERROR: DEMO_PATH must contain 'abs6d': ${DEMO_PATH}" >&2
  exit 1
fi

if [[ "$RUN_PREPROCESS" == true || ( "$RUN_PREPROCESS" == auto && ! -f "$DEMO_PATH" ) ]]; then
  PREPROCESS_ARGS=(
    --input-h5 "$RAW_DEMO_H5"
    --output-h5 "$DEMO_PATH"
    --env-id "${ENV_ID:-FrankaReal-v1}"
    --control-mode "${CONTROL_MODE:-pd_ee_pose}"
    --action-dim 7
    --mask-type "$MASK_TYPE"
    --retain-ratio "$RETAIN_RATIO"
    --mask-value "${MASK_VALUE:-0}"
    --mask-seed "${MASK_SEED:-0}"
    --action-robust-margin "${ACTION_ROBUST_MARGIN:-0.01}"
    --state-robust-margin "${STATE_ROBUST_MARGIN:-0.01}"
    --image-size "${IMAGE_SIZE:-256}"
    --abs6d-position-robust-margin "${ABS6D_POSITION_ROBUST_MARGIN:-0.01}"
  )
  [[ -z "${ACTION_ROTATION_ROBUST_MARGIN:-}" ]] || PREPROCESS_ARGS+=(--action-rotation-robust-margin "$ACTION_ROTATION_ROBUST_MARGIN")
  [[ "$MASK_INCLUDE_ENDPOINTS" == true ]] && PREPROCESS_ARGS+=(--mask-include-endpoints)
  [[ "$OVERWRITE_PREPROCESS" == true ]] && PREPROCESS_ARGS+=(--overwrite)
  [[ -n "${PREPROCESS_NUM_TRAJ:-}" ]] && PREPROCESS_ARGS+=(--num-traj "$PREPROCESS_NUM_TRAJ")
  "$PYTHON_BIN" franka_train/preprocess_franka_abs6d.py "${PREPROCESS_ARGS[@]}"
elif [[ "$RUN_PREPROCESS" == false && ! -f "$DEMO_PATH" ]]; then
  echo "ERROR: abs6d dataset does not exist: $DEMO_PATH" >&2
  exit 1
fi

VISION_ENCODER="${VISION_ENCODER:-dino2}"
if [[ -z "${DINO_MODEL_PATH:-}" ]]; then
  case "$VISION_ENCODER" in
    dino2) DINO_MODEL_PATH="${ROOT_DIR}/Dino/dinov2-small" ;;
    dino3) DINO_MODEL_PATH="${ROOT_DIR}/Dino/dinov3-vits16plus-pretrain-lvd1689m" ;;
    *) echo "ERROR: abs6d deployment supports dino2 or dino3" >&2; exit 1 ;;
  esac
fi
[[ -f "$DINO_MODEL_PATH/config.json" ]] || { echo "ERROR: incomplete DINO model: $DINO_MODEL_PATH" >&2; exit 1; }

ARGS=(
  --exp-name "${EXP_NAME:-FrankaReal_mam_abs6d}"
  --seed "${SEED:-1}"
  --env-id "${ENV_ID:-FrankaReal-v1}"
  --control-mode "${CONTROL_MODE:-pd_ee_pose}"
  --action-dim 10
  --demo-path "$DEMO_PATH"
  --action-norm-path "$DEMO_PATH"
  --demo-type franka_real_mam_abs6d
  --total-iters "${TOTAL_ITERS:-100000}"
  --batch-size "${BATCH_SIZE:-64}"
  --lr "${LR:-1e-4}"
  --obs-horizon "${OBS_HORIZON:-2}"
  --act-horizon "${ACT_HORIZON:-8}"
  --pred-horizon "${PRED_HORIZON:-16}"
  --long-window-backward-length "${LONG_WINDOW_BACKWARD_LENGTH:-0}"
  --long-window-forward-length "${LONG_WINDOW_FORWARD_LENGTH:-32}"
  --short-window-horizon "${SHORT_WINDOW_HORIZON:-0}"
  --mas-long-encode-mode "${MAS_LONG_ENCODE_MODE:-2DConv}"
  --mas-long-conv-output-dim "${MAS_LONG_CONV_OUTPUT_DIM:-128}"
  --noise-model Unet
  --vision-encoder "$VISION_ENCODER"
  --dino-model-path "$DINO_MODEL_PATH"
  --diffusion-step-embed-dim "${DIFFUSION_STEP_EMBED_DIM:-64}"
  --unet-dims ${UNET_DIMS:-256 512 1024}
  --n-groups "${N_GROUPS:-8}"
  --loss-mode "${LOSS_MODE:-average}"
  --loss-mask-area-weight "${LOSS_MASK_AREA_WEIGHT:-0}"
  --obs-mode "${OBS_MODE:-rgb}"
  --num-dataload-workers "${NUM_DATALOAD_WORKERS:-0}"
  --num-validation-set "${NUM_VALIDATION_SET:-0}"
  --valid-freq "${VALID_FREQ:-0}"
  --eval-freq "${EVAL_FREQ:-0}"
  --log-freq "${LOG_FREQ:-1000}"
  --save-start-iter "${SAVE_START_ITER:-0}"
  --save-freq "${SAVE_FREQ:-5000}"
)
[[ "${TORCH_DETERMINISTIC:-true}" == true ]] && ARGS+=(--torch-deterministic) || ARGS+=(--no-torch-deterministic)
[[ "${CUDA:-true}" == true ]] && ARGS+=(--cuda) || ARGS+=(--no-cuda)
[[ "${TRACK:-false}" == true ]] && ARGS+=(--track) || ARGS+=(--no-track)
[[ "${DINO_DATA_AUG:-false}" == true ]] && ARGS+=(--dino-data-aug) || ARGS+=(--no-dino-data-aug)
ARGS+=(--no-capture-video)
[[ -n "${NUM_DEMOS:-50}" ]] && ARGS+=(--num-demos "${NUM_DEMOS:-50}")

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
if (( NPROC_PER_NODE > 1 )); then
  "$PYTHON_BIN" -m torch.distributed.run --standalone \
    --nproc_per_node "$NPROC_PER_NODE" --master_port "${MASTER_PORT:-29533}" \
    franka_train/train_mam_franka_abs6d_multigpu.py "${ARGS[@]}"
else
  "$PYTHON_BIN" franka_train/train_mam_franka_abs6d.py "${ARGS[@]}"
fi
