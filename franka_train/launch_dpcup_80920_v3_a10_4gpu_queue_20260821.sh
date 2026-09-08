#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
DATASET_DIR="${ROOT_DIR}/dpcup_80920_dpr_lerobot_v3"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_v3_abs_raw_256_20260821.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_80920_v3_abs_baseline_q99_train_20260821.h5"
STATE_NORM="${DATASET_DIR}/state_norm.json"
EXP_NAME="FrankaReal_dpcup_80920_v3_pickcup_dualcam_dualdino_aug_unet_dp_15hz_obs2_act8_pred16_q99_a10x4_20260821"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_${EXP_NAME}"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/queue.status"
WAIT_FOR_FILE="${ROOT_DIR}/runs/_mam_aug500_onedemo_inpainting_true_mgeval_equalstep_rerun_20260821/status/mam_aug500_onedemo_inpainting_true_mgeval_equalstep_rerun_20260821_PickCube.done"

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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

write_status "PREPROCESSING dataset=v3 normalization=q01_q99"
echo "[stage 0/6] validating the requested LeRobot v3 dataset"
"${PYTHON_BIN}" - "${DATASET_DIR}" <<'PY'
import json
import sys
from pathlib import Path

dataset_dir = Path(sys.argv[1])
with (dataset_dir / "meta" / "info.json").open(encoding="utf-8") as file:
    info = json.load(file)
with (dataset_dir / "meta" / "stats.json").open(encoding="utf-8") as file:
    stats = json.load(file)
with (dataset_dir / "conversion_report.json").open(encoding="utf-8") as file:
    report = json.load(file)

assert info["codebase_version"] == "v2.1", info["codebase_version"]
assert int(info["fps"]) == 15, info["fps"]
assert int(info["total_episodes"]) == 52, info["total_episodes"]
assert int(info["total_frames"]) == 12264, info["total_frames"]
assert info["features"]["observation.state"]["shape"] == [25]
assert info["features"]["action"]["shape"] == [7]
assert int(report["episodes"]) == 52, report["episodes"]
assert int(report["frames"]) == 12264, report["frames"]
assert len(list((dataset_dir / "data").rglob("episode_*.parquet"))) == 52
for camera in ("base_view", "ego_view"):
    videos = dataset_dir / "videos" / "chunk-000" / f"observation.images.{camera}"
    assert len(list(videos.glob("episode_*.mp4"))) == 52

# v3 fixes the wrapped first Euler component that made v2 span both sides of pi.
action_stats = stats["action"]
assert float(action_stats["q99"][3]) < -2.9, action_stats["q99"][3]
assert float(action_stats["q01"][3]) < -3.2, action_stats["q01"][3]
print(
    "[dataset] ok version=v3 episodes=52 frames=12264 fps=15 "
    "state_dim=25 action_dim=7 cameras=2 corrected_rotation=true"
)
PY

if [[ ! -f "${RAW_H5}" ]]; then
  echo "[stage 1/6] converting v3 LeRobot data to raw Franka HDF5"
  "${PYTHON_BIN}" franka_train/convert_lerobot_to_franka_h5.py \
    --dataset-dir "${DATASET_DIR}" \
    --output-h5 "${RAW_H5}" \
    --image-size 256 \
    --resize-batch-size 64 \
    --resize-device cpu
else
  echo "[stage 1/6] reusing existing v3 raw HDF5: ${RAW_H5}"
fi

if [[ ! -f "${STATE_NORM}" ]]; then
  STATE_NORM_TMP="${STATE_NORM}.tmp"
  if [[ -e "${STATE_NORM_TMP}" ]]; then
    echo "ERROR: stale state-norm temporary file exists: ${STATE_NORM_TMP}" >&2
    exit 1
  fi
  echo "[stage 2/6] generating v3 state_norm.json from T+1 states"
  "${PYTHON_BIN}" STPM/utils/generate_state_norm_json.py \
    --h5_path "${RAW_H5}" \
    --output_path "${STATE_NORM_TMP}" \
    --state-paths '["obs/agent/qpos","obs/agent/qvel","obs/extra/tcp_pose"]' \
    --state_dim 25
  mv "${STATE_NORM_TMP}" "${STATE_NORM}"
else
  echo "[stage 2/6] reusing existing v3 state norm: ${STATE_NORM}"
fi

if [[ ! -f "${TRAIN_H5}" ]]; then
  PREPROCESS_TMP="${TRAIN_H5}.tmp"
  if [[ -e "${PREPROCESS_TMP}" ]]; then
    echo "ERROR: stale preprocessing output exists: ${PREPROCESS_TMP}" >&2
    exit 1
  fi
  echo "[stage 3/6] applying v3-specific 1%/99% robust normalization"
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
  echo "[stage 3/6] reusing existing v3 q99 HDF5: ${TRAIN_H5}"
fi

echo "[stage 4/6] validating v3 lineage and its independent normalization"
"${PYTHON_BIN}" - "${DATASET_DIR}" "${RAW_H5}" "${TRAIN_H5}" "${STATE_NORM}" <<'PY'
import json
import sys
from pathlib import Path

import h5py
import numpy as np

dataset_dir = Path(sys.argv[1]).resolve()
raw_path, train_path, state_norm_path = map(Path, sys.argv[2:])
with (dataset_dir / "conversion_report.json").open(encoding="utf-8") as file:
    report = json.load(file)
with (dataset_dir / "meta" / "stats.json").open(encoding="utf-8") as file:
    source_stats = json.load(file)

with h5py.File(raw_path, "r") as raw:
    traj_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key.rsplit("_", 1)[-1]),
    )
    assert len(traj_keys) == 52
    transitions = sum(int(raw[key]["actions"].shape[0]) for key in traj_keys)
    observations = sum(int(raw[key]["obs/agent/qpos"].shape[0]) for key in traj_keys)
    assert transitions == 12264, transitions
    assert observations == 12316, observations
    source = raw["meta/source_lerobot"][()]
    source = source.decode() if isinstance(source, bytes) else str(source)
    assert Path(source).resolve() == dataset_dir, source
    digest = raw["meta/source_sha256"][()]
    digest = digest.decode() if isinstance(digest, bytes) else str(digest)
    assert digest == report["source_sha256"], (digest, report["source_sha256"])

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["num_episodes"][()]) == 52
    method = meta["normalization_method"][()]
    method = method.decode() if isinstance(method, bytes) else str(method)
    assert method == "robust_min_max_clip", method
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    action_min = np.asarray(meta["action_min"])
    action_max = np.asarray(meta["action_max"])
    assert action_min.shape == (6,)
    assert action_max.shape == (6,)
    np.testing.assert_allclose(action_min, source_stats["action"]["q01"][:6], atol=1e-5)
    np.testing.assert_allclose(action_max, source_stats["action"]["q99"][:6], atol=1e-5)
    assert action_min[3] < -3.2 and action_max[3] < -2.9
    assert meta["state_min"].shape == (25,)
    assert meta["state_max"].shape == (25,)

with state_norm_path.open(encoding="utf-8") as file:
    state_norm = json.load(file)
for key in ("mean", "std", "q01", "q99"):
    assert len(state_norm["norm_stats"]["state"][key]) == 25
assert state_norm["meta"]["state_dim"] == 25
assert state_norm["meta"]["num_state_frames"] == 12316
assert Path(state_norm["meta"]["source_h5"]).resolve() == raw_path.resolve()

print(
    "[validate] ok dataset=v3 episodes=52 transitions=12264 observations=12316 "
    "normalization=v3_q01_q99 corrected_rotation=true"
)
PY

write_status "WAITING_FOR_GPU prerequisite=${WAIT_FOR_FILE} gpus=0,1,2,3"
echo "[stage 5/6] waiting for the existing PickCube job to finish: ${WAIT_FOR_FILE}"
while [[ ! -e "${WAIT_FOR_FILE}" ]]; do
  sleep 60
  write_status "WAITING_FOR_GPU prerequisite=${WAIT_FOR_FILE} gpus=0,1,2,3"
done

if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: refusing to overwrite run directory created while waiting: ${RUN_DIR}" >&2
  exit 1
fi

write_status "RUNNING exp=${EXP_NAME} gpus=0,1,2,3 nproc=4"
echo "[stage 6/6] starting reference-matched 4-GPU A10 DDP training"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
NPROC_PER_NODE=4 \
MASTER_PORT=29551 \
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

write_status "DONE exp=${EXP_NAME} gpus=0,1,2,3"
echo "[done] ${EXP_NAME}"
