#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
DATASET_DIR="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_dpr_lerobot_20260818"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_abs_raw_256_20260820.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_abs_baseline_q99_train_20260820.h5"
STATE_NORM="${DATASET_DIR}/state_norm.json"
EXP_NAME="FrankaReal_dpcup_80920_pickcup_dualcam_dualdino_aug_unet_dp_15hz_obs2_act8_pred16_q99_a800x4_20260820"

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill}"

if [[ ! -f "${RAW_H5}" ]]; then
  if [[ -e "${RAW_H5}.tmp" ]]; then
    echo "ERROR: stale conversion output exists: ${RAW_H5}.tmp" >&2
    exit 1
  fi
  echo "[stage 1/5] converting LeRobot dataset to raw Franka HDF5"
  "${PYTHON_BIN}" franka_train/convert_lerobot_to_franka_h5.py \
    --dataset-dir "${DATASET_DIR}" \
    --output-h5 "${RAW_H5}" \
    --image-size 256 \
    --resize-batch-size 128 \
    --resize-device cuda:0
else
  echo "[stage 1/5] reusing existing raw HDF5: ${RAW_H5}"
fi

echo "[stage 2/5] generating state_norm.json from exact T+1 HDF5 state stream"
"${PYTHON_BIN}" STPM/utils/generate_state_norm_json.py \
  --h5_path "${RAW_H5}" \
  --output_path "${STATE_NORM}" \
  --state-paths '["obs/agent/qpos","obs/agent/qvel","obs/extra/tcp_pose"]' \
  --state_dim 25 \
  --overwrite

if [[ ! -f "${TRAIN_H5}" ]]; then
  PREPROCESS_TMP="${TRAIN_H5}.tmp"
  if [[ -e "${PREPROCESS_TMP}" ]]; then
    echo "ERROR: stale preprocessing output exists: ${PREPROCESS_TMP}" >&2
    exit 1
  fi
  echo "[stage 3/5] applying the reference run's 1%/99% robust q99 preprocessing"
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${PREPROCESS_TMP}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type full \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 256
  mv "${PREPROCESS_TMP}" "${TRAIN_H5}"
else
  echo "[stage 3/5] reusing existing preprocessed HDF5: ${TRAIN_H5}"
fi

echo "[stage 4/5] validating HDF5 metadata, dimensions, normalization, and loader sample"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" "${STATE_NORM}" <<'PY'
import json
import sys

import h5py
import numpy as np

raw_path, train_path, state_norm_path = sys.argv[1:]

with h5py.File(raw_path, "r") as raw:
    traj_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key.rsplit("_", 1)[-1]),
    )
    assert len(traj_keys) == 53, len(traj_keys)
    transitions = 0
    observations = 0
    for key in traj_keys:
        traj = raw[key]
        length = int(traj["actions"].shape[0])
        transitions += length
        observations += int(traj["obs/agent/qpos"].shape[0])
        assert traj["actions"].shape[1:] == (7,)
        assert traj["obs/agent/qpos"].shape == (length + 1, 9)
        assert traj["obs/agent/qvel"].shape == (length + 1, 9)
        assert traj["obs/extra/tcp_pose"].shape == (length + 1, 7)
        assert traj["obs/sensor_data/base_camera/rgb"].shape == (length + 1, 256, 256, 3)
        assert traj["obs/sensor_data/hand_camera/rgb"].shape == (length + 1, 256, 256, 3)
    assert transitions == 12573, transitions
    assert observations == transitions + len(traj_keys), observations

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["num_episodes"][()]) == 53
    method = meta["normalization_method"][()]
    if isinstance(method, bytes):
        method = method.decode()
    assert method == "robust_min_max_clip", method
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    assert meta["action_min"].shape == (6,)
    assert meta["action_max"].shape == (6,)
    assert meta["state_min"].shape == (25,)
    assert meta["state_max"].shape == (25,)
    first = train["traj_0"]
    assert np.max(np.abs(first["actions"][:, :6])) <= 1.000001
    assert np.max(np.abs(first["obs/state"][()])) <= 1.000001

with open(state_norm_path, "r", encoding="utf-8") as file:
    state_norm = json.load(file)
stats = state_norm["norm_stats"]["state"]
for key in ("mean", "std", "q01", "q99"):
    assert len(stats[key]) == 25, (key, len(stats[key]))
assert state_norm["meta"]["state_dim"] == 25
assert state_norm["meta"]["num_state_frames"] == 12626

print(
    f"[validate] ok episodes=53 transitions={transitions} observations={observations} "
    "state_dim=25 action_dim=7 cameras=2"
)
PY

if [[ -d "${ROOT_DIR}/runs/${EXP_NAME}" ]]; then
  echo "ERROR: run directory already exists: ${ROOT_DIR}/runs/${EXP_NAME}" >&2
  exit 1
fi

echo "[stage 5/5] starting 4-GPU A800 DDP training"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
NPROC_PER_NODE=4 \
MASTER_PORT=29531 \
ACTION_DIM=7 \
CONTROL_MODE=pd_ee_pose \
OBS_MODE=rgb \
TOTAL_ITERS=100000 \
BATCH_SIZE=32 \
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
