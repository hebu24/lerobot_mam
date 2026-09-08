#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
LOCAL_WORK_ROOT="${LOCAL_WORK_ROOT:-/root/mamwater_pose0p01_umi_a10x8_gb96_20260903}"
TRAIN_SESSION="mamwater_pose0p01_umi_a10x8_gb96_20260903"
EXP_NAME="FrankaReal_mamwater_mix_083020_low083020_mam_pose0p01_umi_relxyzq99_rowrot6d_dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_a10x8_gb96_20260903"
UMI_H5="${LOCAL_WORK_ROOT}/data/mamwater_mix_083020_low083020_mam_pose0p01_q99_umi_train_20260903.h5"
STATUS_FILE="${LOCAL_WORK_ROOT}/control/status"
WATCH_LOG="${LOCAL_WORK_ROOT}/control/norm_export_watcher.log"

exec >>"${WATCH_LOG}" 2>&1
echo "[watch] waiting for tmux session ${TRAIN_SESSION}"
while tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; do
  sleep 60
done

if [[ ! -f "${STATUS_FILE}" ]] || ! grep -q '^DONE ' "${STATUS_FILE}"; then
  echo "[watch] training did not finish successfully; status follows"
  cat "${STATUS_FILE}" 2>/dev/null || true
  exit 1
fi

RUN_DIR="${LOCAL_WORK_ROOT}/runs/${EXP_NAME}"
[[ -f "${RUN_DIR}/checkpoints/100000.pt" ]] || {
  echo "ERROR: final numbered checkpoint is missing" >&2
  exit 1
}

if [[ -f "${RUN_DIR}/action_norm.json" && -f "${RUN_DIR}/state_norm.json" ]]; then
  echo "[watch] training process already exported both normalization JSONs"
  exit 0
fi

cd "${LOCAL_WORK_ROOT}"
PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/examples/baselines/diffusion_policy:${PYTHONPATH:-}" \
"${PYTHON_BIN}" - "${EXP_NAME}" "${UMI_H5}" <<'PY'
import sys
from types import SimpleNamespace

import h5py
import numpy as np

from franka_train.train_mam_franka_umi import export_umi_normalization_jsons

run_name, data_path = sys.argv[1:]
with h5py.File(data_path, "r") as handle:
    lower = np.asarray(handle["meta/umi_position_q01"], dtype=np.float32)
    upper = np.asarray(handle["meta/umi_position_q99"], dtype=np.float32)
    state_min = np.asarray(handle["meta/state_min"], dtype=np.float32)
    state_max = np.asarray(handle["meta/state_max"], dtype=np.float32)

export_umi_normalization_jsons(
    run_name=run_name,
    args=SimpleNamespace(demo_path=data_path, total_iters=100000),
    dataset=SimpleNamespace(state_min=state_min, state_max=state_max),
    lower=lower,
    upper=upper,
)
PY
echo "[watch] normalization JSON export complete"
