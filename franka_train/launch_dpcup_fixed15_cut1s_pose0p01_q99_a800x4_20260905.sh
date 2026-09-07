#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
DATASET_DIR="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_fixed15_lerobot_cut1s"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_fixed15_lerobot_cut1s_abs_raw_224_20260905.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_fixed15_cut1s_mam_pose0p01_q99_train_20260905.h5"

EXP_NAME="FrankaReal_dpcup_mix_80920v3_82316_fixed15_cut1s_mam_pose0p01_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a800x4_gb128_20260905"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_dpcup_fixed15_cut1s_pose0p01_q99_a800x4_20260905"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"
TRAIN_H5_TMP=""

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
exec 9>"${CONTROL_DIR}/launcher.lock"
if ! flock -n 9; then
  echo "ERROR: fixed15 cup-cut pose0.01 launcher is already running" >&2
  exit 1
fi
exec >>"${LOG_FILE}" 2>&1

write_status() {
  printf '%s host=%s time=%s\n' "$1" "$(hostname)" "$(date -Is)" >"${STATUS_FILE}"
}

on_error() {
  local exit_code=$?
  write_status "FAILED exit_code=${exit_code}"
  exit "${exit_code}"
}
cleanup_temp() {
  if [[ -n "${TRAIN_H5_TMP}" && -f "${TRAIN_H5_TMP}" ]]; then
    rm -f -- "${TRAIN_H5_TMP}"
  fi
}
trap on_error ERR
trap cleanup_temp EXIT

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill-cup-fixed15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$(dirname "${PYTHON_BIN}")/../lib:${LD_LIBRARY_PATH:-}"

[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -d "${DATASET_DIR}" ]] || { echo "ERROR: missing dataset: ${DATASET_DIR}" >&2; exit 1; }
[[ -f "${DATASET_DIR}/cut1s_report.json" ]] || {
  echo "ERROR: missing cut1s report: ${DATASET_DIR}/cut1s_report.json" >&2
  exit 1
}
[[ -f "${ROOT_DIR}/Dino/dinov2-small/config.json" ]] || {
  echo "ERROR: incomplete DINOv2 model" >&2
  exit 1
}
[[ "$(nvidia-smi -L | wc -l)" -eq 4 ]] || {
  echo "ERROR: exactly four local GPUs are required" >&2
  exit 1
}
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'A800')" -eq 4 ]] || {
  echo "ERROR: this launcher requires four A800 GPUs" >&2
  exit 1
}
[[ ! -e "${RUN_DIR}" ]] || {
  echo "ERROR: refusing to overwrite existing run: ${RUN_DIR}" >&2
  exit 1
}

# Raw H5 + preprocessed H5 + checkpoints require roughly 23 GiB.  Refuse to
# start if the shared filesystem cannot keep a reasonable safety margin.
available_kib="$(df -Pk "${ROOT_DIR}" | awk 'NR==2 {print $4}')"
required_kib=$((40 * 1024 * 1024))
if (( available_kib < required_kib )); then
  echo "ERROR: less than 40 GiB is free on the shared filesystem" >&2
  exit 1
fi

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
  | grep -Eq '[0-9]'; then
  echo "ERROR: one or more A800 GPUs are occupied; refusing to oversubscribe" >&2
  exit 1
fi

if [[ ! -f "${RAW_H5}" ]]; then
  write_status "CONVERTING dataset=fixed15_cut1s episodes=106 frames=23833 image_size=224"
  CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" franka_train/convert_lerobot_to_franka_h5.py \
    --dataset-dir "${DATASET_DIR}" \
    --output-h5 "${RAW_H5}" \
    --image-size 224 \
    --resize-batch-size 16 \
    --resize-device cuda:0
else
  echo "[convert] reusing ${RAW_H5}; strict validation follows"
fi

write_status "VALIDATING_RAW dataset=fixed15_cut1s episodes=106 frames=23833"
"${PYTHON_BIN}" - "${DATASET_DIR}" "${RAW_H5}" <<'PY'
import json
import sys
from pathlib import Path

import h5py
import numpy as np

dataset_dir = Path(sys.argv[1]).resolve()
raw_path = Path(sys.argv[2]).resolve()
with (dataset_dir / "meta" / "info.json").open(encoding="utf-8") as stream:
    info = json.load(stream)
with (dataset_dir / "meta" / "stats.json").open(encoding="utf-8") as stream:
    source_stats = json.load(stream)
with (dataset_dir / "cut1s_report.json").open(encoding="utf-8") as stream:
    cut_report = json.load(stream)

assert info["codebase_version"] == "v2.1"
assert int(info["fps"]) == 15
assert int(info["total_episodes"]) == 106
assert int(info["total_frames"]) == 23833
assert info["features"]["observation.state"]["shape"] == [25]
assert info["features"]["action"]["shape"] == [7]
assert int(cut_report["episodes"]) == 106
assert int(cut_report["original_frames"]) == 28810
assert int(cut_report["frames"]) == 23833
assert int(cut_report["trimmed_frames"]) == 4977
assert int(cut_report["tail_frames_after_second_open"]) == 15

with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    assert int(meta["num_episodes"][()]) == 106
    assert int(meta["num_frames"][()]) == 23833
    assert int(meta["control_frequency_hz"][()]) == 15
    assert int(meta["image_size"][()]) == 224
    source = meta["source_lerobot"][()]
    source = source.decode() if isinstance(source, bytes) else str(source)
    assert Path(source).resolve() == dataset_dir
    keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in keys]
    )
    assert actions.shape == (23833, 6)
    q01 = np.quantile(actions, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(actions, 0.99, axis=0).astype(np.float32)
    np.testing.assert_allclose(q01, source_stats["action"]["q01"][:6], atol=1e-6)
    np.testing.assert_allclose(q99, source_stats["action"]["q99"][:6], atol=1e-6)
    print(f"[validate-raw] action_q01={q01.tolist()}")
    print(f"[validate-raw] action_q99={q99.tolist()}")
PY

if [[ ! -f "${TRAIN_H5}" ]]; then
  write_status "PREPROCESSING mask=pose_motion_planning:0.01 endpoints=false min_random=false action=q01/q99 state=q01/q99"
  TRAIN_H5_TMP="${TRAIN_H5}.tmp"
  [[ ! -e "${TRAIN_H5_TMP}" ]] || {
    echo "ERROR: stale preprocessing temporary file exists: ${TRAIN_H5_TMP}" >&2
    exit 1
  }
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${TRAIN_H5_TMP}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type pose_motion_planning \
    --retain-ratio 0.01 \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 224
  mv "${TRAIN_H5_TMP}" "${TRAIN_H5}"
  TRAIN_H5_TMP=""
else
  echo "[preprocess] reusing ${TRAIN_H5}; strict validation follows"
fi

write_status "VALIDATING_PREPROCESSED mask=pose_motion_planning:0.01 normalization=q01/q99"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, train_path = map(Path, sys.argv[1:])


def scalar_text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


with h5py.File(raw_path, "r") as raw:
    raw_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in raw_keys]
    )
    expected_min = np.quantile(actions, 0.01, axis=0).astype(np.float32)
    expected_max = np.quantile(actions, 0.99, axis=0).astype(np.float32)

with h5py.File(train_path, "r") as train:
    meta = train["meta"]
    assert int(meta["num_episodes"][()]) == 106
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["mas_dim"][()]) == 8
    assert int(meta["image_size"][()]) == 224
    assert bool(meta["mas_has_progress"][()])
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert not bool(meta["mask_include_endpoints"][()])
    assert scalar_text(meta["normalization_method"]) == "robust_min_max_clip"
    assert scalar_text(meta["mask_type"]) == "pose_motion_planning"
    assert "action_rotation_robust_margin" not in meta
    assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    np.testing.assert_allclose(meta["action_robust_margins"], np.full(6, 0.01))
    np.testing.assert_allclose(meta["action_min"], expected_min, atol=1e-6)
    np.testing.assert_allclose(meta["action_max"], expected_max, atol=1e-6)
    assert Path(scalar_text(meta["source_h5"])).resolve() == raw_path.resolve()

    keys = sorted(
        (key for key in train if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    total_frames = 0
    total_retained = 0
    retained_histogram = {}
    for key in keys:
        trajectory = train[key]
        length = int(trajectory["actions"].shape[0])
        mask = np.asarray(trajectory["mask"], dtype=bool)
        mas = np.asarray(trajectory["mas"], dtype=np.float32)
        retained = int(length * 0.01)
        assert mask.shape == (length, 7)
        assert np.all(mask == mask[:, :1])
        assert int(mask[:, 0].sum()) == retained
        assert not bool(trajectory["mask_include_endpoints"][()])
        assert mas.shape == (length, 8)
        assert np.isfinite(mas).all()
        assert np.all(mas[:, :7][~mask] == 0.0)
        np.testing.assert_allclose(
            mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6
        )
        total_frames += length
        total_retained += retained
        retained_histogram[retained] = retained_histogram.get(retained, 0) + 1
    assert total_frames == 23833
    print(
        f"[validate-preprocessed] episodes={len(keys)} frames={total_frames} "
        f"retained_rows={total_retained} histogram={retained_histogram} "
        "mask=pose_motion_planning:0.01 endpoints=false normalization=q01/q99"
    )
PY

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
  | grep -Eq '[0-9]'; then
  echo "ERROR: one or more A800 GPUs became occupied before training" >&2
  exit 1
fi

write_status "RUNNING exp=${EXP_NAME} mask=pose_motion_planning:0.01 steps=100000 gpus=4 per_gpu_batch=32 global_batch=128 mas_window=32"
echo "[train] starting ${EXP_NAME}"
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTHON_BIN="${PYTHON_BIN}" \
EXP_NAME="${EXP_NAME}" \
RAW_DEMO_H5="${RAW_H5}" \
DEMO_PATH="${TRAIN_H5}" \
ACTION_NORM_PATH="${TRAIN_H5}" \
RUN_PREPROCESS=false \
PREPROCESS_MASK_ASSIGN_MODE=composition \
MASK_TYPE_LIST='["pose_motion_planning"]' \
MASK_RATIO_LIST='[0.01]' \
MASK_COMPOSITION_LIST='[1.0]' \
MASK_SEED=0 \
ACTION_ROBUST_MARGIN=0.01 \
STATE_ROBUST_MARGIN=0.01 \
IMAGE_SIZE=224 \
NPROC_PER_NODE=4 \
MASTER_PORT=29677 \
NUM_DEMOS=106 \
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
echo "[done] ${EXP_NAME}"
