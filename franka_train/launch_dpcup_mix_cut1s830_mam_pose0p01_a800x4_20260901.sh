#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_lerobot_cut1s_830_abs_raw_224_20260830.h5"
TRAIN_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_cut1s_830_mam_pose0p01_q99_train_20260830.h5"

EXP_NAME="FrankaReal_dpcup_mix_80920v3_82316_cut1s830_mam_pose0p01_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a800x4_20260901"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

write_status "VALIDATING mask=pose_motion_planning:0.01 episodes=106 frames=22292"
"${PYTHON_BIN}" - "${RAW_H5}" "${TRAIN_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, train_path = map(Path, sys.argv[1:])
expected_episodes = 106
expected_frames = 22292


def text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    assert int(meta["num_episodes"][()]) == expected_episodes
    assert int(meta["num_frames"][()]) == expected_frames
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["image_size"][()]) == 224
    assert np.isclose(float(meta["control_frequency_hz"][()]), 15.0)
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
    assert int(meta["image_size"][()]) == 224
    assert int(meta["mas_dim"][()]) == 8
    assert bool(meta["mas_has_progress"][()])
    assert bool(meta["actions_normalized"][()])
    assert bool(meta["states_normalized"][()])
    assert text(meta["normalization_method"]) == "robust_min_max_clip"
    assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
    assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
    np.testing.assert_allclose(meta["action_min"], expected_min, atol=1e-6)
    np.testing.assert_allclose(meta["action_max"], expected_max, atol=1e-6)
    assert text(meta["mask_type"]) == "pose_motion_planning"
    assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
    assert Path(text(meta["source_h5"])).resolve() == raw_path.resolve()
    keys = sorted(
        (key for key in train if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    assert len(keys) == expected_episodes
    total_frames = 0
    retained_rows = 0
    for key in keys:
        trajectory = train[key]
        length = int(trajectory["actions"].shape[0])
        mask = np.asarray(trajectory["mask"])
        mas = np.asarray(trajectory["mas"])
        total_frames += length
        assert mask.shape == (length, 7)
        assert mas.shape == (length, 8)
        assert np.isfinite(mas).all()
        assert np.logical_or(mask == 0, mask == 1).all()
        assert np.all(mask == mask[:, :1])
        expected_retained = int(length * 0.01)
        assert int(mask[:, 0].sum()) == expected_retained
        retained_rows += expected_retained
        assert np.allclose(mas[:, :7][mask == 0], 0.0)
        assert np.allclose(mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6)
    assert total_frames == expected_frames

print(
    f"[validate] pose_motion_planning:0.01 episodes={len(keys)} "
    f"frames={total_frames} retained_rows={retained_rows} q01_q99=true"
)
PY

if [[ "$(nvidia-smi -L | wc -l)" -lt 4 ]]; then
  echo "ERROR: this launcher requires four local GPUs" >&2
  exit 1
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
  | grep -Eq '[0-9]'; then
  echo "ERROR: one or more GPUs are occupied; refusing to oversubscribe" >&2
  exit 1
fi

write_status "RUNNING exp=${EXP_NAME} mask=pose_motion_planning:0.01 steps=100000 gpus=0,1,2,3 per_gpu_batch=32 global_batch=128 mas_window=32"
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
MASTER_PORT=29652 \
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

write_status "DONE exp=${EXP_NAME} gpus=0,1,2,3"
echo "[done] ${EXP_NAME}"
