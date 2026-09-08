#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
DATASET_DIR="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_fixed15_0905"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_fixed15_0905_abs_raw_224.h5"
POSE_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_fixed15_0905_mam_pose0p01_min2random_plus_endpoints_q99_train.h5"
ORIENTATION_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_fixed15_0905_mam_orientation0p01_min2random_plus_endpoints_q99_train.h5"

POSE_EXP="FrankaReal_mamwater_mix_083020_low083020_fixed15_0905_mam_pose0p01_min2random_plus_endpoints_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_gb96_20260905"
ORIENTATION_EXP="FrankaReal_mamwater_mix_083020_low083020_fixed15_0905_mam_orientation0p01_min2random_plus_endpoints_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_gb128_20260905"
POSE_RUN_DIR="${ROOT_DIR}/runs/${POSE_EXP}"
ORIENTATION_RUN_DIR="${ROOT_DIR}/runs/${ORIENTATION_EXP}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_mamwater_fixed15_0905_q99_a10x8_20260905"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
exec 9>"${CONTROL_DIR}/launcher.lock"
if ! flock -n 9; then
  echo "ERROR: fixed15 q99 water launcher is already running" >&2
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
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill-water-fixed15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$(dirname "${PYTHON_BIN}")/../lib:${LD_LIBRARY_PATH:-}"

[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -d "${DATASET_DIR}" ]] || { echo "ERROR: missing dataset: ${DATASET_DIR}" >&2; exit 1; }
[[ -f "${ROOT_DIR}/Dino/dinov2-small/config.json" ]] || {
  echo "ERROR: incomplete DINOv2 model" >&2
  exit 1
}
[[ "$(nvidia-smi -L | wc -l)" -eq 8 ]] || {
  echo "ERROR: exactly eight local GPUs are required" >&2
  exit 1
}
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'A10')" -eq 8 ]] || {
  echo "ERROR: this launcher expects eight A10 GPUs" >&2
  exit 1
}
for run_dir in "${POSE_RUN_DIR}" "${ORIENTATION_RUN_DIR}"; do
  [[ ! -e "${run_dir}" ]] || {
    echo "ERROR: refusing to overwrite existing run: ${run_dir}" >&2
    exit 1
  }
done

# The raw H5, two preprocessed H5 files and two retained checkpoint sets need
# roughly 33 GB.  Keep a safety margin for other shared jobs and filesystem
# metadata before creating any new artifact.
available_kib="$(df -Pk "${ROOT_DIR}" | awk 'NR==2 {print $4}')"
required_kib=$((40 * 1024 * 1024))
if (( available_kib < required_kib )); then
  echo "ERROR: less than 40 GiB is free on the shared filesystem" >&2
  exit 1
fi

wait_for_all_gpus() {
  local phase="$1"
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | grep -Eq '[0-9]'; do
    write_status "WAITING_FOR_GPUS phase=${phase} requested=0,1,2,3,4,5,6,7"
    sleep 30
  done
}

if [[ ! -f "${RAW_H5}" ]]; then
  wait_for_all_gpus conversion
  write_status "CONVERTING source=fixed15_0905 episodes=100 frames=22492 image_size=224"
  CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" franka_train/convert_lerobot_to_franka_h5.py \
    --dataset-dir "${DATASET_DIR}" \
    --output-h5 "${RAW_H5}" \
    --image-size 224 \
    --resize-batch-size 16 \
    --resize-device cuda:0
else
  echo "[convert] reusing ${RAW_H5}; strict validation follows"
fi

write_status "VALIDATING_RAW source=fixed15_0905 episodes=100 frames=22492"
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

assert info["codebase_version"] == "v2.1"
assert int(info["fps"]) == 15
assert int(info["total_episodes"]) == 100
assert int(info["total_frames"]) == 22492
assert info["features"]["observation.state"]["shape"] == [25]
assert info["features"]["action"]["shape"] == [7]

with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    assert int(meta["num_episodes"][()]) == 100
    assert int(meta["num_frames"][()]) == 22492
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
    assert actions.shape == (22492, 6)
    q01 = np.quantile(actions, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(actions, 0.99, axis=0).astype(np.float32)
    np.testing.assert_allclose(q01, source_stats["action"]["q01"][:6], atol=1e-6)
    np.testing.assert_allclose(q99, source_stats["action"]["q99"][:6], atol=1e-6)
    print(f"[validate-raw] actions q01={q01.tolist()}")
    print(f"[validate-raw] actions q99={q99.tolist()}")
PY

preprocess_one() {
  local mask_type="$1"
  local output_h5="$2"
  if [[ -f "${output_h5}" ]]; then
    echo "[preprocess] reusing ${output_h5}; strict validation follows"
    return
  fi
  write_status "PREPROCESSING mask=${mask_type}:0.01 random_rows=min2 endpoints=added action=q01/q99 state=q01/q99"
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
    --state-robust-margin 0.01 \
    --image-size 224
}

preprocess_one pose_motion_planning "${POSE_H5}"
preprocess_one orientation "${ORIENTATION_H5}"

write_status "VALIDATING_PREPROCESSED masks=pose0.01,orientation0.01 normalization=q01/q99"
"${PYTHON_BIN}" - "${RAW_H5}" "${POSE_H5}" "${ORIENTATION_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, pose_path, orientation_path = map(Path, sys.argv[1:])
expected_margins = np.full(6, 0.01, dtype=np.float32)


def scalar_text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


def selected_indices(length, seed):
    count = min(length, max(2, int(length * 0.01)))
    indices = np.arange(length, dtype=np.int64)
    np.random.default_rng(seed).shuffle(indices)
    random_rows = indices[:count]
    selected = np.unique(
        np.concatenate((random_rows, np.asarray([0, length - 1], dtype=np.int64)))
    )
    return random_rows, selected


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
        assert scalar_text(meta["normalization_method"]) == "robust_min_max_clip"
        assert scalar_text(meta["mask_type"]) == expected_type
        assert "action_rotation_robust_margin" not in meta
        assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
        assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
        np.testing.assert_allclose(meta["action_robust_margins"], expected_margins)
        np.testing.assert_allclose(meta["action_quantile_lower"], expected_margins)
        np.testing.assert_allclose(meta["action_quantile_upper"], 1.0 - expected_margins)
        np.testing.assert_allclose(meta["action_min"], expected_min, atol=1e-6)
        np.testing.assert_allclose(meta["action_max"], expected_max, atol=1e-6)
        assert Path(scalar_text(meta["source_h5"])).resolve() == raw_path.resolve()

        keys = sorted(
            (key for key in train if key.startswith("traj_")),
            key=lambda key: int(key[5:]),
        )
        total_frames = 0
        total_retained_rows = 0
        retained_histogram = {}
        for key in keys:
            trajectory = train[key]
            mask = np.asarray(trajectory["mask"], dtype=bool)
            mas = np.asarray(trajectory["mas"], dtype=np.float32)
            length = int(trajectory["actions"].shape[0])
            source_episode_id = int(trajectory["source_episode_id"][()])
            random_rows, selected = selected_indices(length, source_episode_id)
            expected_mask = np.zeros((length, 7), dtype=bool)
            expected_mask[np.ix_(selected, dimensions)] = True
            np.testing.assert_array_equal(mask, expected_mask)
            assert set(random_rows.tolist()).issubset(set(selected.tolist()))
            assert selected[0] == 0 and selected[-1] == length - 1
            assert mas.shape == (length, 8)
            assert np.isfinite(mas).all()
            assert np.all(mas[:, :7][~mask] == 0.0)
            np.testing.assert_allclose(
                mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6
            )
            total_frames += length
            count = int(selected.size)
            total_retained_rows += count
            retained_histogram[count] = retained_histogram.get(count, 0) + 1
        assert total_frames == 22492
        print(
            f"[validate-preprocessed] {expected_type}:0.01 frames={total_frames} "
            f"retained_rows={total_retained_rows} histogram={retained_histogram} "
            "normalization=q01/q99"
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
  write_status "RUNNING mask=${mask_type}:0.01 exp=${exp_name} gpus=8 per_gpu_batch=${batch_size} global_batch=${global_batch} steps=100000"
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
  MASK_SEED=0 \
  ACTION_ROBUST_MARGIN=0.01 \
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
  SAVE_START_ITER=50000 \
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

# Preserve the prior experiments' effective global batches while using all
# eight A10s: pose 8*12=96, then orientation 8*16=128.
run_training pose_motion_planning "${POSE_H5}" "${POSE_EXP}" 12 29675
run_training orientation "${ORIENTATION_H5}" "${ORIENTATION_EXP}" 16 29676

write_status "DONE pose_exp=${POSE_EXP} orientation_exp=${ORIENTATION_EXP}"
echo "[done] fixed15 q99 water pose0.01 and orientation0.01 training finished"
