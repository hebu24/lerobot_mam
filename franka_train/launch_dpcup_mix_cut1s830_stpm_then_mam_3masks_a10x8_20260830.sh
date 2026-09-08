#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
RAW_H5="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_lerobot_cut1s_830_abs_raw_224_20260830.h5"

STPM_PID=47751
STPM_CONFIG="${ROOT_DIR}/STPM/config/dpcup_mix_cut1s_830_maniskill_v6_d544_l5_obs6_gap2_seed42_6epoch_20260830.yaml"
STPM_RUN="${ROOT_DIR}/STPM_dpcup_mix_80920v3_82316_cut1s_830_maniskill_v6_d544_l5_obs6_gap2_seed42_6epoch_20260830"
STPM_LOG="${STPM_RUN}/train.log"
STPM_CKPT="${STPM_RUN}/checkpoints/reward_best_endpoint.pt"
STPM_FINAL="${STPM_RUN}/checkpoints/reward_final.pt"
STPM_EVAL_DIR="${STPM_RUN}/train_episode_smoke_eval"

DATA_PREFIX="${ROOT_DIR}/franka_train/data/franka_mam/dpcup_mix_80920v3_82316_cut1s_830"
POINTS2D001_H5="${DATA_PREFIX}_mam_2dpoints0p01_q99_train_20260830.h5"
POINTS001_H5="${DATA_PREFIX}_mam_3dpoints0p01_q99_train_20260830.h5"
POINTS1_H5="${DATA_PREFIX}_mam_3dpoints1_q99_train_20260830.h5"

EXP_SUFFIX="dualcam_dualdino_aug_unet_15hz_obs2_act8_pred16_mas32_q99_a10x8_20260830"
POINTS2D001_EXP="FrankaReal_dpcup_mix_80920v3_82316_cut1s830_mam_2dpoints0p01_${EXP_SUFFIX}"
POINTS001_EXP="FrankaReal_dpcup_mix_80920v3_82316_cut1s830_mam_3dpoints0p01_${EXP_SUFFIX}"
POINTS1_EXP="FrankaReal_dpcup_mix_80920v3_82316_cut1s830_mam_3dpoints1_${EXP_SUFFIX}"

CONTROL_DIR="${ROOT_DIR}/runs/_queue_dpcup_mix_cut1s830_mam_2dpoints0p01_3dpoints0p01_3dpoints1_mas32_a10x8_20260830"
LOG_FILE="${CONTROL_DIR}/launcher.log"
STATUS_FILE="${CONTROL_DIR}/status"

cd "${ROOT_DIR}"
mkdir -p "${CONTROL_DIR}"
for run in "${ROOT_DIR}/runs/${POINTS2D001_EXP}" "${ROOT_DIR}/runs/${POINTS001_EXP}" "${ROOT_DIR}/runs/${POINTS1_EXP}"; do
  if [[ -e "${run}" ]]; then
    echo "ERROR: refusing to overwrite existing run: ${run}" >&2
    exit 1
  fi
done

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

wait_for_stpm() {
  while true; do
    if [[ -f "${STPM_FINAL}" ]] && grep -q "Training done\." "${STPM_LOG}"; then
      echo "[stpm] training complete: ${STPM_FINAL}"
      return
    fi
    if ! kill -0 "${STPM_PID}" 2>/dev/null \
      && ! pgrep -f -- "STPM/train_STPM.py --config ${STPM_CONFIG}" >/dev/null; then
      echo "ERROR: STPM process ended without final checkpoint/completion marker" >&2
      exit 1
    fi
    write_status "WAITING_FOR_STPM pid=${STPM_PID} checkpoint=${STPM_FINAL}"
    sleep 30
  done
}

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

wait_for_stpm
if [[ ! -f "${STPM_CKPT}" ]]; then
  echo "ERROR: STPM best endpoint checkpoint is missing: ${STPM_CKPT}" >&2
  exit 1
fi

write_status "VALIDATING_STPM strict_mam_load=true train_episodes=1,2,3"
"${PYTHON_BIN}" - "${STPM_CONFIG}" "${STPM_CKPT}" <<'PY'
import sys
from pathlib import Path

import torch
import yaml

root = Path("/cephfs/shared/Yanbang/maniskill")
sys.path.insert(0, str(root / "mam_infer_tmp"))
from deployment.model_server.mam_models.stpm import RewardTransformer

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
model_config = config["model"]
camera_names = config["general"]["camera_names"]
model = RewardTransformer(
    d_model=int(model_config["d_model"]),
    state_dim=int(model_config["state_dim"]),
    n_layers=int(model_config["n_layers"]),
    n_heads=int(model_config["n_heads"]),
    dropout=float(model_config["dropout"]),
    num_cameras=len(camera_names),
)
checkpoint = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
result = model.load_state_dict(checkpoint["model"], strict=True)
assert not result.missing_keys and not result.unexpected_keys
for key in ("val_sequence_mse", "val_endpoint_mse", "step"):
    assert key in checkpoint, f"checkpoint metadata missing {key}"
print(
    "[stpm-compat] mam_infer_tmp strict load passed; "
    f"step={checkpoint['step']} sequence_mse={checkpoint['val_sequence_mse']:.8f} "
    f"endpoint_mse={checkpoint['val_endpoint_mse']:.8f}"
)
PY

CUDA_VISIBLE_DEVICES=0 "${PYTHON_BIN}" STPM/eval_offline.py \
  --checkpoint "${STPM_CKPT}" \
  --config "${STPM_CONFIG}" \
  --dataset "${RAW_H5}" \
  --episode-ids 1 2 3 \
  --batch-size 4 \
  --num-workers 2 \
  --device cuda \
  --output-dir "${STPM_EVAL_DIR}" \
  --no-progress-bar

"${PYTHON_BIN}" - "${STPM_EVAL_DIR}/summary.json" "${STPM_EVAL_DIR}/predictions.csv" <<'PY'
import csv
import json
import math
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
assert summary["selected_episodes"] == [1, 2, 3]
values = [float(row["pred_progress"]) for row in csv.DictReader(open(sys.argv[2], encoding="utf-8"))]
assert values and all(math.isfinite(value) for value in values)
assert min(values) >= 0.0 and max(values) <= 1.0
assert max(values) - min(values) >= 0.25, "STPM train-set output range is unexpectedly narrow"
print(
    f"[stpm-range] train episodes=1,2,3 points={len(values)} "
    f"min={min(values):.6f} max={max(values):.6f} mean={sum(values)/len(values):.6f}"
)
PY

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

preprocess_single_mask "${POINTS2D001_H5}" points 0.01
preprocess_single_mask "${POINTS001_H5}" 3D_points 0.01
preprocess_single_mask "${POINTS1_H5}" 3D_points 1.0

write_status "VALIDATING_MAM_DATASETS source_frames=22292 masks=3"
"${PYTHON_BIN}" - "${RAW_H5}" "${POINTS2D001_H5}" "${POINTS001_H5}" "${POINTS1_H5}" <<'PY'
import sys
from pathlib import Path

import h5py
import numpy as np

raw_path, points2d001_path, points001_path, points1_path = map(Path, sys.argv[1:])
expected_episodes = 106
expected_frames = 22292

with h5py.File(raw_path, "r") as raw:
    meta = raw["meta"]
    assert int(meta["num_episodes"][()]) == expected_episodes
    assert int(meta["num_frames"][()]) == expected_frames
    assert int(meta["action_dim"][()]) == 7
    assert int(meta["state_dim"][()]) == 25
    assert int(meta["image_size"][()]) == 224
    assert np.isclose(float(meta["control_frequency_hz"][()]), 15.0)
    raw_keys = sorted((key for key in raw if key.startswith("traj_")), key=lambda key: int(key[5:]))
    actions = np.concatenate([np.asarray(raw[key]["actions"], dtype=np.float32)[:, :6] for key in raw_keys])
    assert actions.shape == (expected_frames, 6)
    expected_min = np.quantile(actions, 0.01, axis=0).astype(np.float32)
    expected_max = np.quantile(actions, 0.99, axis=0).astype(np.float32)


def text(dataset):
    value = dataset[()]
    return value.decode() if isinstance(value, bytes) else str(value)


def validate(path, mask_type, retain_ratio):
    with h5py.File(path, "r") as train:
        meta = train["meta"]
        assert int(meta["num_episodes"][()]) == expected_episodes
        assert int(meta["action_dim"][()]) == 7
        assert int(meta["state_dim"][()]) == 25
        assert int(meta["mas_dim"][()]) == 8
        assert bool(meta["mas_has_progress"][()])
        assert bool(meta["actions_normalized"][()]) and bool(meta["states_normalized"][()])
        assert text(meta["normalization_method"]) == "robust_min_max_clip"
        assert np.isclose(float(meta["action_robust_margin"][()]), 0.01)
        assert np.isclose(float(meta["state_robust_margin"][()]), 0.01)
        assert np.allclose(np.asarray(meta["action_min"]), expected_min, atol=1e-6)
        assert np.allclose(np.asarray(meta["action_max"]), expected_max, atol=1e-6)
        assert text(meta["mask_type"]) == mask_type
        assert np.isclose(float(meta["retain_ratio"][()]), retain_ratio)
        assert Path(text(meta["source_h5"])).resolve() == raw_path.resolve()
        keys = sorted((key for key in train if key.startswith("traj_")), key=lambda key: int(key[5:]))
        assert len(keys) == expected_episodes
        for key in keys:
            trajectory = train[key]
            mask = np.asarray(trajectory["mask"])
            mas = np.asarray(trajectory["mas"])
            length = int(trajectory["actions"].shape[0])
            assert mask.shape == (length, 7) and mas.shape == (length, 8)
            assert np.isfinite(mas).all() and np.logical_or(mask == 0, mask == 1).all()
            assert np.allclose(mas[:, :7][mask == 0], 0.0)
            assert np.allclose(mas[:, 7], np.linspace(0.0, 1.0, length), atol=1e-6)
            retained = int(length * retain_ratio)
            if mask_type == "points":
                assert np.all(mask[:, 2:] == 0)
                assert np.all(mask[:, 0] == mask[:, 1])
                assert int(mask[:, 0].sum()) == retained
            elif mask_type == "3D_points":
                assert np.all(mask[:, 3:] == 0)
                assert np.all(mask[:, 0] == mask[:, 1]) and np.all(mask[:, 1] == mask[:, 2])
                assert int(mask[:, 0].sum()) == retained
            else:
                raise AssertionError(f"unexpected mask type: {mask_type}")
        print(f"[validate] {mask_type}:{retain_ratio:g} episodes={len(keys)} frames={expected_frames}")


validate(points2d001_path, "points", 0.01)
validate(points001_path, "3D_points", 0.01)
validate(points1_path, "3D_points", 1.0)
print("[validate] source, q01/q99 normalization, progress, and all single-mask contracts passed")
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

run_mam "${POINTS2D001_EXP}" "${POINTS2D001_H5}" points 0.01 29630
run_mam "${POINTS001_EXP}" "${POINTS001_H5}" 3D_points 0.01 29631
run_mam "${POINTS1_EXP}" "${POINTS1_H5}" 3D_points 1.0 29632

write_status "DONE points2d001_exp=${POINTS2D001_EXP} points001_exp=${POINTS001_EXP} points1_exp=${POINTS1_EXP}"
echo "[done] STPM validation and all three single-mask MAM experiments finished"
