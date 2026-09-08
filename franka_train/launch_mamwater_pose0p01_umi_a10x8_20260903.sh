#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_lerobot_abs_raw_224_20260831.h5"
REFERENCE_H5="${ROOT_DIR}/franka_train/data/franka_mam/mamwater_mix_083020_low083020_mam_pose0p01_q99_train_20260831.h5"
DINO_MODEL_PATH="${ROOT_DIR}/Dino/dinov2-small"

# Ceph is nearly full. Keep the generated 6.3 GB UMI dataset and checkpoints on
# the GPU VM local disk. Override LOCAL_WORK_ROOT only with another spacious path.
LOCAL_WORK_ROOT="${LOCAL_WORK_ROOT:-/root/mamwater_pose0p01_umi_a10x8_gb96_20260903}"
UMI_H5="${LOCAL_WORK_ROOT}/data/mamwater_mix_083020_low083020_mam_pose0p01_q99_umi_train_20260903.h5"
EXP_NAME="FrankaReal_mamwater_mix_083020_low083020_mam_pose0p01_umi_relxyzq99_rowrot6d_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_a10x8_gb96_20260903"
RUN_DIR="${LOCAL_WORK_ROOT}/runs/${EXP_NAME}"
CONTROL_DIR="${LOCAL_WORK_ROOT}/control"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

mkdir -p "${LOCAL_WORK_ROOT}/data" "${LOCAL_WORK_ROOT}/runs" "${CONTROL_DIR}"
exec 9>"${CONTROL_DIR}/launcher.lock"
if ! flock -n 9; then
  echo "ERROR: launcher is already active: ${CONTROL_DIR}" >&2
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

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-maniskill-umi}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$(dirname "${PYTHON_BIN}")/../lib:${LD_LIBRARY_PATH:-}"

[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${RAW_H5}" ]] || { echo "ERROR: missing raw H5: ${RAW_H5}" >&2; exit 1; }
[[ -f "${REFERENCE_H5}" ]] || { echo "ERROR: missing reference H5: ${REFERENCE_H5}" >&2; exit 1; }
[[ -f "${DINO_MODEL_PATH}/config.json" ]] || { echo "ERROR: incomplete DINOv2 model" >&2; exit 1; }
[[ "$(nvidia-smi -L | wc -l)" -eq 8 ]] || { echo "ERROR: exactly 8 GPUs are required" >&2; exit 1; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -Eq '[0-9]'; then
  echo "ERROR: one or more GPUs are occupied; refusing to oversubscribe" >&2
  exit 1
fi

if [[ ! -f "${UMI_H5}" ]]; then
  write_status "PREPROCESSING mask=pose_motion_planning:0.01 umi=relative_se3_row_rotation6d"
  echo "[preprocess] generating ${UMI_H5}"
  "${PYTHON_BIN}" "${ROOT_DIR}/franka_train/preprocess_franka_umi.py" \
    --input-h5 "${RAW_H5}" \
    --output-h5 "${UMI_H5}" \
    --env-id FrankaReal-v1 \
    --control-mode pd_ee_pose \
    --action-dim 7 \
    --mask-type pose_motion_planning \
    --retain-ratio 0.01 \
    --mask-value 0 \
    --mask-seed 0 \
    --action-robust-margin 0.01 \
    --state-robust-margin 0.01 \
    --image-size 224 \
    --umi-obs-horizon 2 \
    --umi-pred-horizon 16 \
    --umi-position-robust-margin 0.01
else
  echo "[preprocess] reusing ${UMI_H5}; validation follows"
fi

write_status "VALIDATING dataset=${UMI_H5} against=${REFERENCE_H5}"
"${PYTHON_BIN}" - "${REFERENCE_H5}" "${UMI_H5}" <<'PY'
import sys

import h5py
import numpy as np

reference_path, umi_path = sys.argv[1:]


def text(value):
    value = value[()]
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


with h5py.File(reference_path, "r") as reference, h5py.File(umi_path, "r") as umi:
    meta = umi["meta"]
    assert int(meta["num_episodes"][()]) == 100
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["umi_action_dim"][()]) == 10
    assert int(meta["umi_mas_step_dim"][()]) == 11
    assert int(meta["umi_obs_horizon"][()]) == 2
    assert int(meta["umi_pred_horizon"][()]) == 16
    assert int(meta["umi_schema_version"][()]) == 1
    assert text(meta["mask_type"]) == "pose_motion_planning"
    assert text(meta["umi_action_representation"]) == "relative_se3_row_rotation6d_gripper"
    assert np.isclose(float(meta["retain_ratio"][()]), 0.01)
    assert np.isclose(float(meta["umi_position_robust_margin"][()]), 0.01)
    np.testing.assert_allclose(meta["action_min"], reference["meta/action_min"])
    np.testing.assert_allclose(meta["action_max"], reference["meta/action_max"])
    np.testing.assert_allclose(meta["state_min"], reference["meta/state_min"])
    np.testing.assert_allclose(meta["state_max"], reference["meta/state_max"])
    keys = sorted(
        (key for key in umi if key.startswith("traj_")),
        key=lambda key: int(key[5:]),
    )
    assert len(keys) == 100
    retained = 0
    frames = 0
    for key in keys:
        np.testing.assert_array_equal(umi[key]["mask"], reference[key]["mask"])
        assert umi[key]["umi_absolute_actions"].shape[1] == 7
        frames += int(umi[key]["actions"].shape[0])
        retained += int(np.asarray(umi[key]["mask"])[:, 0].sum())
    assert frames == 20836
    print(
        f"[validate] exact original pose0.01 masks preserved; "
        f"retained_rows={retained}; UMI q01={meta['umi_position_q01'][()].tolist()} "
        f"q99={meta['umi_position_q99'][()].tolist()}"
    )
PY

write_status "RUNNING exp=${EXP_NAME} gpus=8 per_gpu_batch=12 global_batch=96"
echo "[train] starting ${EXP_NAME}"
cd "${LOCAL_WORK_ROOT}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node 8 \
  --master_port 29661 \
  "${ROOT_DIR}/franka_train/train_mam_franka_umi_multigpu.py" \
  --exp-name "${EXP_NAME}" \
  --seed 1 \
  --torch-deterministic \
  --cuda \
  --no-track \
  --no-capture-video \
  --env-id FrankaReal-v1 \
  --control-mode pd_ee_pose \
  --demo-type franka_real_mam_umi \
  --demo-path "${UMI_H5}" \
  --action-norm-path "${UMI_H5}" \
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
echo "[done] UMI pose0.01 training finished"
