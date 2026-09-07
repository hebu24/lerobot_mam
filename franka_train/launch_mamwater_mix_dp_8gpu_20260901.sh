#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
DATASET_DIR="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot_abs_raw_224_20260831.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_dp_q99_train_224_20260901.h5"

EXP_NAME="FrankaReal_mamwater_mix_083020_low083020_dualcam_dualdino_aug_unet_dp_15hz_obs2_act8_pred16_q99_gpu8_20260901"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_${EXP_NAME}"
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

write_status "VALIDATING dataset=${DATASET_DIR}"
"${PYTHON_BIN}" - "${DATASET_DIR}" "${RAW_H5}" <<'PY'
import json
import sys
from pathlib import Path

import h5py

dataset_dir = Path(sys.argv[1]).resolve()
raw_path = Path(sys.argv[2])

with (dataset_dir / "meta" / "info.json").open(encoding="utf-8") as file:
    info = json.load(file)
assert info["codebase_version"] == "v2.1"
assert int(info["fps"]) == 15
assert int(info["total_episodes"]) == 100
assert int(info["total_frames"]) == 20836
assert int(info["total_tasks"]) == 2
assert info["features"]["observation.state"]["shape"] == [25]
assert info["features"]["action"]["shape"] == [7]
assert len(list((dataset_dir / "data").rglob("episode_*.parquet"))) == 100
for camera in ("base_view", "ego_view"):
    video_dir = dataset_dir / "videos" / "chunk-000" / f"observation.images.{camera}"
    assert len(list(video_dir.glob("episode_*.mp4"))) == 100

with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    source = meta["source_lerobot"][()]
    source = source.decode() if isinstance(source, bytes) else str(source)
    assert Path(source).resolve() == dataset_dir
    assert int(meta["num_episodes"][()]) == 100
    assert int(meta["num_frames"][()]) == 20836
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["image_size"][()]) == 224
    assert not bool(meta["actions_normalized"][()])
    assert not bool(meta["states_normalized"][()])
    keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    transitions = 0
    observations = 0
    for key in keys:
        trajectory = raw[key]
        length = int(trajectory["actions"].shape[0])
        transitions += length
        observations += int(trajectory["obs/agent/qpos"].shape[0])
        assert trajectory["actions"].shape == (length, 7)
        assert trajectory["obs/agent/qpos"].shape == (length + 1, 9)
        assert trajectory["obs/agent/qvel"].shape == (length + 1, 9)
        assert trajectory["obs/extra/tcp_pose"].shape == (length + 1, 7)
        for camera in ("base_camera", "hand_camera"):
            assert trajectory[f"obs/sensor_data/{camera}/rgb"].shape == (
                length + 1,
                224,
                224,
                3,
            )
    assert transitions == 20836
    assert observations == 20936

print(
    "[dataset] ok episodes=100 transitions=20836 observations=20936 "
    "tasks=2 state_dim=25 action_dim=7 cameras=2 image_size=224"
)
PY

if [[ ! -f "${TRAIN_H5}" ]]; then
  PREPROCESS_TMP="${TRAIN_H5}.tmp"
  if [[ -e "${PREPROCESS_TMP}" ]]; then
    echo "ERROR: stale preprocessing output exists: ${PREPROCESS_TMP}" >&2
    exit 1
  fi
  write_status "PREPROCESSING mask=full normalization=q01_q99 image_size=224"
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${PREPROCESS_TMP}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type full \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 224
  mv "${PREPROCESS_TMP}" "${TRAIN_H5}"
else
  echo "[preprocess] reusing ${TRAIN_H5}"
fi

write_status "VALIDATING_PREPROCESSED dataset=${TRAIN_H5}"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, train_path = map(Path, sys.argv[1:])


def text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


with h5py.File(raw_path, "r") as raw:
    keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    raw_actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in keys]
    )
    raw_states = np.concatenate(
        [
            np.concatenate(
                [
                    np.asarray(raw[key]["obs/agent/qpos"], dtype=np.float32),
                    np.asarray(raw[key]["obs/agent/qvel"], dtype=np.float32),
                    np.asarray(raw[key]["obs/extra/tcp_pose"], dtype=np.float32),
                ],
                axis=1,
            )
            for key in keys
        ]
    )
    expected_action_min = np.quantile(raw_actions, 0.01, axis=0).astype(np.float32)
    expected_action_max = np.quantile(raw_actions, 0.99, axis=0).astype(np.float32)
    expected_state_min = np.quantile(raw_states, 0.01, axis=0).astype(np.float32)
    expected_state_max = np.quantile(raw_states, 0.99, axis=0).astype(np.float32)

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert int(meta["num_episodes"][()]) == 100
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["image_size"][()]) == 224
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert text(meta["normalization_method"]) == "robust_min_max_clip"
    assert text(meta["mask_type"]) == "full"
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    np.testing.assert_allclose(meta["action_min"], expected_action_min, atol=1e-6)
    np.testing.assert_allclose(meta["action_max"], expected_action_max, atol=1e-6)
    np.testing.assert_allclose(meta["state_min"], expected_state_min, atol=1e-6)
    np.testing.assert_allclose(meta["state_max"], expected_state_max, atol=1e-6)
    assert Path(text(meta["source_h5"])).resolve() == raw_path.resolve()
    keys = sorted(
        (key for key in train if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    assert len(keys) == 100
    for key in keys:
        trajectory = train[key]
        assert np.max(np.abs(trajectory["actions"][:, :6])) <= 1.000001
        assert np.max(np.abs(trajectory["obs/state"])) <= 1.000001

print(
    "[validate] full-mask DP data ok episodes=100 frames=20836 "
    "normalization=q01_q99 image_size=224"
)
PY

if ! command -v nvidia-smi >/dev/null 2>&1; then
  write_status "BLOCKED_NO_GPU_HOST requested=8 prepared=${TRAIN_H5}"
  echo "ERROR: nvidia-smi is unavailable; run this launcher from an 8-GPU pod" >&2
  trap - ERR
  exit 2
fi
if [[ "$(nvidia-smi -L | wc -l)" -lt 8 ]]; then
  write_status "BLOCKED_INSUFFICIENT_GPUS requested=8"
  echo "ERROR: this launcher requires eight local GPUs" >&2
  trap - ERR
  exit 2
fi

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
  | grep -Eq '[0-9]'; do
  write_status "WAITING_FOR_GPUS requested=0,1,2,3,4,5,6,7"
  sleep 30
done

if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: refusing to overwrite run directory created while waiting: ${RUN_DIR}" >&2
  exit 1
fi

write_status "RUNNING exp=${EXP_NAME} gpus=0,1,2,3,4,5,6,7 nproc=8 per_gpu_batch=16 global_batch=128"
echo "[train] starting reference-matched 8-GPU Franka DP training"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
IMAGE_SIZE=224 \
NPROC_PER_NODE=8 \
MASTER_PORT=29651 \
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
