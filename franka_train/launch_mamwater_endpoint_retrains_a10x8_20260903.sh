#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot_abs_raw_224_20260831.h5"
POSE_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_mam_pose0p01_min2random_plus_endpoints_xyzq99_rotq999_train_20260903.h5"
ORIENTATION_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_mam_orientation0p01_min2random_plus_endpoints_xyzq99_rotq999_train_20260903.h5"

POSE_EXP="FrankaReal_mamwater_mix_083020_low083020_mam_pose0p01_min2random_plus_endpoints_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_xyzq99_rotq999_a10x8_gb96_20260903"
ORIENTATION_EXP="FrankaReal_mamwater_mix_083020_low083020_mam_orientation0p01_min2random_plus_endpoints_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_xyzq99_rotq999_a10x8_gb128_20260903"
POSE_RUN_DIR="${ROOT_DIR}/runs/${POSE_EXP}"
ORIENTATION_RUN_DIR="${ROOT_DIR}/runs/${ORIENTATION_EXP}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_mamwater_min2random_plus_endpoints_retrains_a10x8_20260903"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
exec 9>"${CONTROL_DIR}/launcher.lock"
if ! flock -n 9; then
  echo "ERROR: min2-random-plus-endpoints retraining launcher is already running" >&2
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
trap on_error ERR

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python executable is missing: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${RAW_H5}" ]]; then
  echo "ERROR: raw HDF5 is missing: ${RAW_H5}" >&2
  exit 1
fi
if [[ ! -f "${ROOT_DIR}/Dino/dinov2-small/config.json" ]]; then
  echo "ERROR: DINOv2 checkpoint is incomplete" >&2
  exit 1
fi
if [[ "$(nvidia-smi -L | wc -l)" -ne 8 ]]; then
  echo "ERROR: this launcher requires exactly eight local GPUs" >&2
  exit 1
fi
for run_dir in "${POSE_RUN_DIR}" "${ORIENTATION_RUN_DIR}"; do
  if [[ -e "${run_dir}" ]]; then
    echo "ERROR: refusing to overwrite existing run: ${run_dir}" >&2
    exit 1
  fi
done

wait_for_all_gpus() {
  local phase="$1"
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | grep -Eq '[0-9]'; do
    write_status "WAITING_FOR_GPUS phase=${phase} requested=0,1,2,3,4,5,6,7"
    sleep 30
  done
}

preprocess_one() {
  local mask_type="$1"
  local output_h5="$2"
  if [[ -f "${output_h5}" ]]; then
    echo "[preprocess] reusing existing candidate ${output_h5}; validation follows"
    return
  fi
  write_status "PREPROCESSING mask=${mask_type}:0.01 random_rows=min2 endpoints=added xyz=q01/q99 rotation=q0.001/q0.999"
  "${PYTHON_BIN}" franka_train/preprocess_franka.py \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${output_h5}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type "${mask_type}" \
    --retain-ratio 0.01 \
    --mask-include-endpoints \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --action-rotation-robust-margin 0.001 \
    --state-robust-margin 0.01 \
    --image-size 224
}

preprocess_one pose_motion_planning "${POSE_H5}"
preprocess_one orientation "${ORIENTATION_H5}"

write_status "VALIDATING datasets=pose0.01,orientation0.01 random_rows=min2 endpoints=added"
"${PYTHON_BIN}" - "${RAW_H5}" "${POSE_H5}" "${ORIENTATION_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, pose_path, orientation_path = map(Path, sys.argv[1:])
expected_margins = np.asarray([0.01, 0.01, 0.01, 0.001, 0.001, 0.001])


def text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


def random_plus_endpoint_indices(length, retain_num, seed):
    random_indices = np.arange(length, dtype=np.int64)
    np.random.default_rng(seed).shuffle(random_indices)
    original_random = random_indices[:retain_num]
    endpoints = np.asarray([0, length - 1], dtype=np.int64)
    return original_random, np.unique(np.concatenate((original_random, endpoints)))


with h5py.File(raw_path, "r") as raw:
    raw_keys = sorted(
        (key for key in raw if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    assert len(raw_keys) == 100
    actions = np.concatenate(
        [np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in raw_keys]
    )
    assert actions.shape == (20836, 6)
    expected_min = np.asarray(
        [np.quantile(actions[:, dim], margin) for dim, margin in enumerate(expected_margins)],
        dtype=np.float32,
    )
    expected_max = np.asarray(
        [
            np.quantile(actions[:, dim], 1.0 - margin)
            for dim, margin in enumerate(expected_margins)
        ],
        dtype=np.float32,
    )

for path, expected_type, dimensions in (
    (pose_path, "pose_motion_planning", tuple(range(7))),
    (orientation_path, "orientation", (3, 4, 5)),
):
    with h5py.File(path, "r") as train:
        meta = train["meta"]
        assert int(meta["num_episodes"][()]) == 100
        assert int(meta["action_dim"][()]) == 7
        assert int(meta["state_dim"][()]) == 25
        assert int(meta["mas_dim"][()]) == 8
        assert bool(meta["mas_has_progress"][()])
        assert bool(meta["mask_include_endpoints"][()])
        assert bool(meta["actions_clipped_to_norm_range"][()])
        assert text(meta["normalization_method"]) == "robust_min_max_clip"
        assert text(meta["mask_type"]) == expected_type
        assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
        assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
        assert np.isclose(float(meta["action_rotation_robust_margin"][()]), 0.001)
        np.testing.assert_allclose(meta["action_robust_margins"], expected_margins)
        np.testing.assert_allclose(meta["action_quantile_lower"], expected_margins)
        np.testing.assert_allclose(meta["action_quantile_upper"], 1.0 - expected_margins)
        np.testing.assert_allclose(meta["action_min"], expected_min, atol=1e-6)
        np.testing.assert_allclose(meta["action_max"], expected_max, atol=1e-6)
        assert Path(text(meta["source_h5"])).resolve() == raw_path.resolve()

        keys = sorted(
            (key for key in train if key.startswith("traj_")),
            key=lambda key: int(key[5:]),
        )
        total_frames = 0
        total_retained_rows = 0
        retained_count_histogram = {}
        for key in keys:
            trajectory = train[key]
            mask = np.asarray(trajectory["mask"], dtype=bool)
            mas = np.asarray(trajectory["mas"], dtype=np.float32)
            length = int(trajectory["actions"].shape[0])
            source_episode_id = int(trajectory["source_episode_id"][()])
            original_count = min(length, max(2, int(length * 0.01)))
            original_random, selected = random_plus_endpoint_indices(
                length, original_count, source_episode_id
            )
            count = int(selected.size)
            expected_mask = np.zeros((length, 7), dtype=bool)
            expected_mask[np.ix_(selected, dimensions)] = True
            np.testing.assert_array_equal(mask, expected_mask)
            assert set(original_random.tolist()).issubset(set(selected.tolist()))
            assert selected[0] == 0 and selected[-1] == length - 1
            assert bool(trajectory["mask_include_endpoints"][()])
            assert mas.shape == (length, 8)
            assert np.isfinite(mas).all()
            assert np.all(mas[:, :7][~mask] == 0.0)
            np.testing.assert_allclose(
                mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6
            )
            total_frames += length
            total_retained_rows += count
            retained_count_histogram[count] = retained_count_histogram.get(count, 0) + 1
        assert total_frames == 20836
        assert total_retained_rows == 402
        assert retained_count_histogram == {3: 3, 4: 92, 5: 5}
        print(
            f"[validate] {expected_type}:0.01 frames={total_frames} "
            f"retained_rows={total_retained_rows} histogram={retained_count_histogram} "
            "random_rows=min2 histogram={2:95,3:5} endpoints=added "
            "xyz=q01/q99 rotation=q0.001/q0.999"
        )
PY

run_training() {
  local mask_type="$1"
  local train_h5="$2"
  local exp_name="$3"
  local batch_size="$4"
  local master_port="$5"
  local global_batch=$((batch_size * 8))

  wait_for_all_gpus "${mask_type}"
  write_status "RUNNING mask=${mask_type}:0.01 exp=${exp_name} gpus=8 per_gpu_batch=${batch_size} global_batch=${global_batch}"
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
  MASK_RATIO_LIST='[0.01]' \
  MASK_COMPOSITION_LIST='[1.0]' \
  MASK_INCLUDE_ENDPOINTS=true \
  MASK_SEED=0 \
  ACTION_ROBUST_MARGIN=0.01 \
  ACTION_ROTATION_ROBUST_MARGIN=0.001 \
  STATE_ROBUST_MARGIN=0.01 \
  IMAGE_SIZE=224 \
  NPROC_PER_NODE=8 \
  MASTER_PORT="${master_port}" \
  NUM_DEMOS=100 \
  ACTION_DIM=7 \
  CONTROL_MODE=pd_ee_pose \
  OBS_MODE=rgb \
  TOTAL_ITERS=100000 \
  BATCH_SIZE="${batch_size}" \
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
  echo "[train] finished ${exp_name}"
}

# Preserve each old experiment's global batch: pose A800x6 used 6*16=96;
# orientation A10x8 used 8*16=128.  Both retrains consume all eight A10s.
run_training pose_motion_planning "${POSE_H5}" "${POSE_EXP}" 12 29655
run_training orientation "${ORIENTATION_H5}" "${ORIENTATION_EXP}" 16 29656

write_status "DONE pose_exp=${POSE_EXP} orientation_exp=${ORIENTATION_EXP}"
echo "[done] min2-random-plus-endpoints pose0.01 and orientation0.01 retraining finished"
