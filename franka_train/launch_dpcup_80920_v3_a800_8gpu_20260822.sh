#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_v3_abs_raw_256_20260821.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_v3_abs_baseline_q99_train_20260821.h5"
EXP_NAME="FrankaReal_dpcup_80920_v3_pickcup_dualcam_dualdino_aug_unet_dp_15hz_obs2_act8_pred16_q99_a800x8_20260822"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_${EXP_NAME}"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: refusing to overwrite existing run directory: ${RUN_DIR}" >&2
  exit 1
fi

exec >> "${LOG_FILE}" 2>&1

write_status() {
  printf '%s host=%s time=%s\n' "$1" "$(hostname)" "$(date -Is)" > "${STATUS_FILE}"
}

on_error() {
  local exit_code=$?
  write_status "FAILED exit_code=${exit_code}"
  exit "${exit_code}"
}
trap on_error ERR

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill}"

write_status "VALIDATING exp=${EXP_NAME} gpus=0,1,2,3,4,5,6,7"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, train_path = map(Path, sys.argv[1:])
assert raw_path.is_file(), raw_path
assert train_path.is_file(), train_path

with h5py.File(raw_path, "r") as raw:
    assert int(raw["meta/num_episodes"][()]) == 52
    source = raw["meta/source_lerobot"][()]
    source = source.decode() if isinstance(source, bytes) else str(source)
    assert Path(source).resolve().name == "dpcup_80920_dpr_lerobot_v3"

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert int(meta["num_episodes"][()]) == 52
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    action_min = np.asarray(meta["action_min"])
    action_max = np.asarray(meta["action_max"])
    assert action_min[3] < -3.2 and action_max[3] < -2.9

print("[validate] v3 q99 dataset ok episodes=52 state_dim=25 action_dim=7")
PY

write_status "RUNNING exp=${EXP_NAME} gpus=0,1,2,3,4,5,6,7 nproc=8 per_gpu_batch=16 global_batch=128"
echo "[launch] starting 8-GPU A800 DDP training with global batch 128"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
NPROC_PER_NODE=8 \
MASTER_PORT=29561 \
ACTION_DIM=7 \
CONTROL_MODE=pd_ee_pose \
OBS_MODE=rgb \
TOTAL_ITERS=100000 \
BATCH_SIZE=16 \
LR=5e-5 \
OBS_HORIZON=2 \
ACT_HORIZON=8 \
PRED_HORIZON=16 \
NOISE_MODEL=Unet \
VISION_ENCODER=dino2 \
DINO_MODEL_PATH="${ROOT_DIR}/Dino/dinov2-small" \
DINO_DATA_AUG=true \
DIFFUSION_STEP_EMBED_DIM=64 \
UNET_DIMS="256 512 1024" \
N_GROUPS=8 \
LOG_FREQ=1000 \
EVAL_FREQ=0 \
VALID_FREQ=0 \
NUM_VALIDATION_SET=0 \
SAVE_START_ITER=30000 \
SAVE_FREQ=10000 \
NUM_DATALOAD_WORKERS=2 \
SEED=1 \
TORCH_DETERMINISTIC=true \
CUDA=true \
TRACK=false \
CAPTURE_VIDEO=false \
bash franka_train/run_train_baseline_franka_multigpu.sh

write_status "DONE exp=${EXP_NAME} gpus=0,1,2,3,4,5,6,7"
echo "[done] ${EXP_NAME}"
