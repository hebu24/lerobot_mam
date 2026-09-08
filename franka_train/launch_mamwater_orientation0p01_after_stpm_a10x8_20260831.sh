#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot_abs_raw_224_20260831.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_mam_orientation0p01_q99_train_20260831.h5"

STPM_RUN="${ROOT_DIR}/STPM_mamwater_mix_083020_low083020_maniskill_v6_d544_l5_obs6_gap2_seed42_6epoch_20260831"
STPM_STATUS="${STPM_RUN}/status"
STPM_CKPT="${STPM_RUN}/checkpoints/reward_best_endpoint.pt"
STPM_FINAL="${STPM_RUN}/checkpoints/reward_final.pt"

EXP_NAME="FrankaReal_mamwater_mix_083020_low083020_mam_orientation0p01_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_20260831"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_mamwater_mix_083020_low083020_mam_orientation0p01_mas32_a10x8_20260831"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: refusing to overwrite existing run: ${RUN_DIR}" >&2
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

wait_for_stpm() {
  while true; do
    local stpm_state=""
    if [[ -f "${STPM_STATUS}" ]]; then
      stpm_state="$(head -n 1 "${STPM_STATUS}")"
    fi
    if [[ "${stpm_state}" == DONE* ]] \
      && [[ -f "${STPM_CKPT}" ]] \
      && [[ -f "${STPM_FINAL}" ]]; then
      echo "[stpm] complete: ${stpm_state}"
      return
    fi
    if [[ "${stpm_state}" == FAILED* ]]; then
      echo "ERROR: STPM pipeline failed: ${stpm_state}" >&2
      exit 1
    fi
    write_status "WAITING_FOR_STPM checkpoint=${STPM_CKPT}"
    sleep 30
  done
}

wait_for_all_gpus() {
  if [[ "$(nvidia-smi -L | wc -l)" -lt 8 ]]; then
    echo "ERROR: this launcher requires eight local GPUs" >&2
    exit 1
  fi
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | grep -Eq '[0-9]'; do
    write_status "WAITING_FOR_GPUS requested=0,1,2,3,4,5,6,7"
    sleep 30
  done
}

wait_for_stpm
wait_for_all_gpus

if [[ ! -f "${RAW_H5}" ]]; then
  echo "ERROR: raw HDF5 is missing: ${RAW_H5}" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_H5}" ]]; then
  write_status "PREPROCESSING mask=orientation:0.01 q01_q99=true image_size=224"
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${TRAIN_H5}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type orientation \
    --retain-ratio 0.01 \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 224
else
  echo "[preprocess] reusing ${TRAIN_H5}"
fi

write_status "VALIDATING mask=orientation:0.01 episodes=100 frames=20836"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, train_path = map(Path, sys.argv[1:])
expected_episodes = 100
expected_frames = 20836


def text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


with h5py.File(raw_path, "r") as raw:
    raw_meta = raw["meta"]
    assert int(raw_meta["num_episodes"][()]) == expected_episodes
    assert int(raw_meta["num_frames"][()]) == expected_frames
    assert int(raw_meta["action_dim"][()]) == 7
    assert int(raw_meta["state_dim"][()]) == 25
    assert int(raw_meta["image_size"][()]) == 224
    assert np.isclose(float(raw_meta["control_frequency_hz"][()]), 15.0)
    raw_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in raw_keys]
    )
    assert actions.shape == (expected_frames, 6)
    expected_min = np.quantile(actions, 0.01, axis=0).astype(np.float32)
    expected_max = np.quantile(actions, 0.99, axis=0).astype(np.float32)

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert int(meta["num_episodes"][()]) == expected_episodes
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["mas_dim"][()]) == 8
    assert bool(meta["mas_has_progress"][()])
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert text(meta["normalization_method"]) == "robust_min_max_clip"
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    assert np.allclose(np.asarray(meta["action_min"]), expected_min, atol=1e-6)
    assert np.allclose(np.asarray(meta["action_max"]), expected_max, atol=1e-6)
    assert text(meta["mask_type"]) == "orientation"
    assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
    assert Path(text(meta["source_h5"])).resolve() == raw_path.resolve()
    keys = sorted(
        (key for key in train if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    assert len(keys) == expected_episodes
    total_frames = 0
    total_retained_rows = 0
    for key in keys:
        trajectory = train[key]
        mask = np.asarray(trajectory["mask"])
        mas = np.asarray(trajectory["mas"])
        length = int(trajectory["actions"].shape[0])
        total_frames += length
        assert mask.shape == (length, 7)
        assert mas.shape == (length, 8)
        assert np.isfinite(mas).all()
        assert np.logical_or(mask == 0, mask == 1).all()
        assert np.all(mask[:, :3] == 0)
        assert np.all(mask[:, 6] == 0)
        assert np.all(mask[:, 3] == mask[:, 4])
        assert np.all(mask[:, 4] == mask[:, 5])
        retained_rows = int(mask[:, 3].sum())
        assert retained_rows == int(length * 0.01)
        total_retained_rows += retained_rows
        assert np.allclose(mas[:, :7][mask == 0], 0.0)
        assert np.allclose(mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6)
    assert total_frames == expected_frames
    print(
        f"[validate] orientation:0.01 episodes={len(keys)} frames={total_frames} "
        f"retained_orientation_rows={total_retained_rows} q01/q99=true"
    )
PY

wait_for_all_gpus
write_status "RUNNING exp=${EXP_NAME} mask=orientation:0.01 steps=100000 gpus=8 per_gpu_batch=16 global_batch=128 mas_window=32"
echo "[train] starting ${EXP_NAME}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
PREPROCESS_MASK_ASSIGN_MODE=composition \
MASK_TYPE_LIST='["orientation"]' \
MASK_RATIO_LIST='[0.01]' \
MASK_COMPOSITION_LIST='[1.0]' \
MASK_SEED=0 \
ACTION_ROBUST_MARGIN=0.01 \
STATE_ROBUST_MARGIN=0.01 \
IMAGE_SIZE=224 \
NPROC_PER_NODE=8 \
MASTER_PORT=29640 \
NUM_DEMOS=100 \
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
LONG_WINDOW_BACKWARD_LENGTH=0 \
LONG_WINDOW_FORWARD_LENGTH=32 \
SHORT_WINDOW_HORIZON=0 \
MAS_LONG_ENCODE_MODE=2DConv \
MAS_LONG_CONV_OUTPUT_DIM=128 \
LOSS_MODE=average \
LOSS_MASK_AREA_WEIGHT=0 \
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
bash franka_train/run_train_mam_franka.sh

write_status "DONE exp=${EXP_NAME}"
echo "[done] orientation0.01 MAM experiment finished"
