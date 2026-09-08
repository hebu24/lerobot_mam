#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
SOURCE_DIR="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_lerobot_stpm_v30_224"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_stpm_v30_224_abs_raw_224_20260824.h5"
POSE_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_stpm_v30_224_mam_pose0p01_q99_train_20260824.h5"
POINTS_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_stpm_v30_224_mam_3dpoints1_q99_train_20260824.h5"

POSE_EXP="FrankaReal_dpcup_mix_80920v3_82316_mam_pose0p01_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_20260824"
POINTS_EXP="FrankaReal_dpcup_mix_80920v3_82316_mam_3dpoints1_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_20260824"
POSE_RUN="${ROOT_DIR}/runs/${POSE_EXP}"
POINTS_RUN="${ROOT_DIR}/runs/${POINTS_EXP}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_dpcup_mix_106_mam_pose0p01_3dpoints1_mas32_a10x8_20260824"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
if [[ -e "${POSE_RUN}" || -e "${POINTS_RUN}" ]]; then
  echo "ERROR: refusing to overwrite an existing run: ${POSE_RUN} or ${POINTS_RUN}" >&2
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

wait_for_all_gpus() {
  local phase="$1"
  if [[ "$(nvidia-smi -L | wc -l)" -lt 8 ]]; then
    echo "ERROR: this launcher requires eight local GPUs" >&2
    exit 1
  fi
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | grep -Eq '[0-9]'; do
    write_status "WAITING_FOR_GPUS phase=${phase} requested=0,1,2,3,4,5,6,7"
    sleep 30
  done
}

if [[ ! -f "${RAW_H5}" ]]; then
  write_status "CONVERTING source=lerobot_v3.0 episodes=106 frames=26815 image_size=224"
  echo "[convert] ${SOURCE_DIR} -> ${RAW_H5}"
  "${PYTHON_BIN}" franka_train/convert_lerobot_v30_to_franka_h5.py \
    --dataset-dir "${SOURCE_DIR}" \
    --output-h5 "${RAW_H5}"
else
  echo "[convert] reusing existing raw HDF5: ${RAW_H5}"
fi

preprocess_single_mask() {
  local output_h5="$1"
  local mask_type="$2"
  local retain_ratio="$3"
  if [[ -f "${output_h5}" ]]; then
    echo "[preprocess] reusing ${output_h5}"
    return
  fi
  write_status "PREPROCESSING mask=${mask_type}:${retain_ratio} q01_q99=true image_size=224"
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${output_h5}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type "${mask_type}" \
    --retain-ratio "${retain_ratio}" \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 224
}

preprocess_single_mask "${POSE_H5}" pose_motion_planning 0.01
preprocess_single_mask "${POINTS_H5}" 3D_points 1.0

write_status "VALIDATING source_q99_and_single_mask_contracts"
"${PYTHON_BIN}" - "${SOURCE_DIR}" "${RAW_H5}" "${POSE_H5}" "${POINTS_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

source_dir, raw_path, pose_path, points_path = map(Path, sys.argv[1:])
expected_episodes = 106
expected_frames = 26815

with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    assert int(meta["num_episodes"][()]) == expected_episodes
    assert int(meta["num_frames"][()]) == expected_frames
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["image_size"][()]) == 224
    assert np.isclose(float(meta["control_frequency_hz"][()]), 15.0)
    source = meta["source_lerobot"][()]
    source = source.decode() if isinstance(source, bytes) else str(source)
    assert Path(source).resolve() == source_dir.resolve()
    raw_traj_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda value: int(value.split("_")[-1]),
    )
    assert len(raw_traj_keys) == expected_episodes
    raw_actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in raw_traj_keys],
        axis=0,
    )
    assert raw_actions.shape == (expected_frames, 6)
    expected_action_min = np.quantile(raw_actions, 0.01, axis=0).astype(np.float32)
    expected_action_max = np.quantile(raw_actions, 0.99, axis=0).astype(np.float32)


def scalar_text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


def validate(path: Path, expected_mask: str) -> None:
    with h5py.File(path, "r") as train:
        meta = train["meta"]
        assert int(meta["num_episodes"][()]) == expected_episodes
        assert int(meta["action_dim"][()]) == 7
        assert int(meta["state_dim"][()]) == 25
        assert int(meta["mas_dim"][()]) == 8
        assert bool(meta["mas_has_progress"][()])
        assert bool(meta["actions_normalized"][()])
        assert bool(meta["states_normalized"][()])
        assert bool(meta["actions_clipped_to_norm_range"][()])
        assert bool(meta["states_clipped_to_norm_range"][()])
        assert scalar_text(meta["normalization_method"]) == "robust_min_max_clip"
        assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
        assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
        assert np.array_equal(np.asarray(meta["normalized_action_dims"]), np.arange(6))
        assert np.array_equal(np.asarray(meta["normalized_state_dims"]), np.arange(25))
        assert np.allclose(np.asarray(meta["action_min"]), expected_action_min, atol=1e-6)
        assert np.allclose(np.asarray(meta["action_max"]), expected_action_max, atol=1e-6)
        assert np.isfinite(np.asarray(meta["state_min"])).all()
        assert np.isfinite(np.asarray(meta["state_max"])).all()
        assert scalar_text(meta["mask_type"]) == expected_mask
        assert np.isclose(
            float(meta["retain_ratio"][()]),
            0.01 if expected_mask == "pose_motion_planning" else 1.0,
        )
        source_h5 = Path(scalar_text(meta["source_h5"])).resolve()
        assert source_h5 == raw_path.resolve()
        traj_keys = sorted(
            (key for key in train if key.startswith("traj_")),
            key=lambda value: int(value.split("_")[-1]),
        )
        assert len(traj_keys) == expected_episodes
        for key in traj_keys:
            trajectory = train[key]
            mask = np.asarray(trajectory["mask"])
            mas = np.asarray(trajectory["mas"])
            length = int(trajectory["actions"].shape[0])
            assert mask.shape == (length, 7)
            assert mas.shape == (length, 8)
            assert np.isfinite(mas).all()
            assert np.logical_or(mask == 0, mask == 1).all()
            assert np.allclose(mas[:, :7][mask == 0], 0.0)
            assert np.allclose(mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6)
            assert np.max(np.abs(mas[:, :7])) <= 1.000001
            if expected_mask == "pose_motion_planning":
                assert np.all(mask == mask[:, :1])
                assert int(mask[:, 0].sum()) == max(1, int(length * 0.01))
            else:
                assert np.all(mask[:, :3] == 1)
                assert np.all(mask[:, 3:] == 0)
        print(
            f"[validate] {expected_mask} episodes={len(traj_keys)} "
            f"q01={expected_action_min.tolist()} q99={expected_action_max.tolist()}"
        )


validate(pose_path, "pose_motion_planning")
validate(points_path, "3D_points")
print("[validate] exact LeRobot-v3 source, q99 normalization, and both masks are valid")
PY

run_mam() {
  local exp_name="$1"
  local train_h5="$2"
  local mask_type="$3"
  local retain_ratio="$4"
  local master_port="$5"

  wait_for_all_gpus "${exp_name}"
  write_status "RUNNING exp=${exp_name} mask=${mask_type}:${retain_ratio} steps=100000 gpus=8 per_gpu_batch=16 global_batch=128 mas_window=32"
  echo "[train] starting ${exp_name}"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  PYTHON_BIN="${PYTHON_BIN}" \
  EXP_NAME="${exp_name}" \
  RAW_DEMO_H5="${RAW_H5}" \
  DEMO_PATH="${train_h5}" \
  ACTION_NORM_PATH="${train_h5}" \
  RUN_PREPROCESS=false \
  PREPROCESS_MASK_ASSIGN_MODE=composition \
  MASK_TYPE_LIST="[\"${mask_type}\"]" \
  MASK_RATIO_LIST="[${retain_ratio}]" \
  MASK_COMPOSITION_LIST='[1.0]' \
  MASK_SEED=0 \
  ACTION_ROBUST_MARGIN=0.01 \
  STATE_ROBUST_MARGIN=0.01 \
  IMAGE_SIZE=224 \
  NPROC_PER_NODE=8 \
  MASTER_PORT="${master_port}" \
  NUM_DEMOS=106 \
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
  write_status "FINISHED exp=${exp_name}"
}

run_mam "${POSE_EXP}" "${POSE_H5}" pose_motion_planning 0.01 29574
run_mam "${POINTS_EXP}" "${POINTS_H5}" 3D_points 1.0 29575

write_status "DONE pose_exp=${POSE_EXP} points_exp=${POINTS_EXP}"
echo "[done] both single-mask experiments finished"
