#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot_abs_raw_224_20260831.h5"
DINO_MODEL_PATH="${ROOT_DIR}/Dino/dinov2-small"
ACCELERATOR_LABEL="${ACCELERATOR_LABEL:-a10}"

ABS6D_H5="${ABS6D_H5:-${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_mam_pose0p01_min2random_plus_endpoints_abs6d_rowrot6d_xyzq99_train_20260903.h5}"
EXP_NAME="FrankaReal_mamwater_mix_083020_low083020_mam_pose0p01_min2random_plus_endpoints_abs6d_rowrot6d_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_xyzq99_${ACCELERATOR_LABEL}x8_gb96_20260903"
RUN_DIR="${ROOT_DIR}/runs/${EXP_NAME}"
CONTROL_DIR="${ROOT_DIR}/runs/_queue_mamwater_pose0p01_abs6d_${ACCELERATOR_LABEL}x8_gb96_20260903"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

mkdir -p "$(dirname "${ABS6D_H5}")" "${ROOT_DIR}/runs" "${CONTROL_DIR}"
exec 9>"${CONTROL_DIR}/launcher.lock"
if ! flock -n 9; then
  echo "ERROR: absolute rotation-6D launcher is already active" >&2
  exit 1
fi
if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: refusing to overwrite existing run: ${RUN_DIR}" >&2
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

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/franka_train:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill-abs6d}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$(dirname "${PYTHON_BIN}")/../lib:${LD_LIBRARY_PATH:-}"

[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${RAW_H5}" ]] || { echo "ERROR: missing raw H5: ${RAW_H5}" >&2; exit 1; }
[[ -f "${DINO_MODEL_PATH}/config.json" ]] || { echo "ERROR: incomplete DINOv2 model" >&2; exit 1; }
[[ "$(nvidia-smi -L | wc -l)" -eq 8 ]] || { echo "ERROR: exactly 8 GPUs are required" >&2; exit 1; }
if [[ "${ACCELERATOR_LABEL}" == "a800" ]]; then
  [[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'A800')" -eq 8 ]] || {
    echo "ERROR: ACCELERATOR_LABEL=a800 requires exactly eight A800 GPUs" >&2
    exit 1
  }
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -Eq '[0-9]'; then
  echo "ERROR: one or more GPUs are occupied; refusing to oversubscribe" >&2
  exit 1
fi

if [[ ! -f "${ABS6D_H5}" ]]; then
  write_status "PREPROCESSING mask=pose:0.01 random_rows=min2 endpoints=added action=absolute_row_rotation6d"
  "${PYTHON_BIN}" "${ROOT_DIR}/franka_train/preprocess_franka_abs6d.py" \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${ABS6D_H5}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type pose_motion_planning \
    --retain-ratio 0.01 \
    --mask-include-endpoints \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --action-rotation-robust-margin 0.001 \
    --state-robust-margin 0.01 \
    --image-size 224 \
    --abs6d-position-robust-margin 0.01
else
  echo "[preprocess] reusing ${ABS6D_H5}; strict validation follows"
fi

write_status "VALIDATING dataset=${ABS6D_H5}"
"${PYTHON_BIN}" - "${ABS6D_H5}" <<'PY'
import sys

import h5py
import numpy as np

path = sys.argv[1]
with h5py.File(path, "r") as handle:
    meta = handle["meta"]
    assert int(meta["num_episodes"][()]) == 100
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["mas_dim"][()]) == 8
    assert int(meta["abs6d_action_dim"][()]) == 10
    assert int(meta["abs6d_mas_step_dim"][()]) == 11
    assert int(meta["abs6d_schema_version"][()]) == 1
    assert bool(meta["mask_include_endpoints"][()])
    assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
    np.testing.assert_allclose(
        meta["action_robust_margins"],
        [0.01, 0.01, 0.01, 0.001, 0.001, 0.001],
    )
    np.testing.assert_allclose(meta["abs6d_position_q01"], meta["action_min"][:3])
    np.testing.assert_allclose(meta["abs6d_position_q99"], meta["action_max"][:3])
    keys = sorted(
        (key for key in handle if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    retained_histogram = {}
    frames = 0
    for key in keys:
        trajectory = handle[key]
        length = int(trajectory["actions"].shape[0])
        mask = np.asarray(trajectory["mask"], dtype=bool)
        retained = int(mask[:, 0].sum())
        retained_histogram[retained] = retained_histogram.get(retained, 0) + 1
        assert mask[0].all() and mask[-1].all()
        assert trajectory["abs6d_actions"].shape == (length, 10)
        assert np.isfinite(trajectory["abs6d_actions"][...]).all()
        frames += length
    assert frames == 20836
    assert retained_histogram == {3: 3, 4: 92, 5: 5}
print("[validate] abs6d action=10, MAS=11, frames=20836, retained={3:3,4:92,5:5}")
PY

write_status "RUNNING exp=${EXP_NAME} gpus=8 per_gpu_batch=12 global_batch=96"
cd "${ROOT_DIR}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node 8 \
  --master_port 29663 \
  "${ROOT_DIR}/franka_train/train_mam_franka_abs6d_multigpu.py" \
  --exp-name "${EXP_NAME}" \
  --seed 1 \
  --torch-deterministic \
  --cuda \
  --no-track \
  --no-capture-video \
  --env-id FrankaReal-v1 \
  --control-mode pd_ee_pose \
  --demo-type franka_real_mam_abs6d \
  --demo-path "${ABS6D_H5}" \
  --action-norm-path "${ABS6D_H5}" \
  --action-dim 10 \
  --num-demos 100 \
  --total-iters 100000 \
  --batch-size 12 \
  --lr 5e-5 \
  --obs-horizon 2 \
  --act-horizon 8 \
  --pred-horizon 16 \
  --noise-model Unet \
  --vision-encoder dino2 \
  --dino-model-path "${DINO_MODEL_PATH}" \
  --dino-data-aug \
  --diffusion-step-embed-dim 64 \
  --unet-dims 256 512 1024 \
  --n-groups 8 \
  --long-window-backward-length 0 \
  --long-window-forward-length 32 \
  --short-window-horizon 0 \
  --mas-long-encode-mode 2DConv \
  --mas-long-conv-output-dim 128 \
  --loss-mode average \
  --loss-mask-area-weight 0 \
  --obs-mode rgb \
  --log-freq 1000 \
  --eval-freq 0 \
  --valid-freq 0 \
  --num-validation-set 0 \
  --num-eval-episodes 0 \
  --num-eval-envs 0 \
  --save-start-iter 30000 \
  --save-freq 10000 \
  --num-dataload-workers 2 \
  --sim-backend physx_cpu \
  --no-inpainting \
  --no-eval-progress-bar

write_status "DONE exp=${EXP_NAME}"
echo "[done] absolute rotation-6D pose0.01 training finished"
