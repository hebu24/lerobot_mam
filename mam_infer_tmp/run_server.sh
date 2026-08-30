#!/usr/bin/env bash
# Usage: bash run_server.sh [port] <stpm_ckpt> <mam_ckpt> <mas_recording> [dino_path]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-10099}"
STPM_CKPT="${2:-${STPM_CKPT:-}}"
MAM_CKPT="${3:-${MAM_CKPT:-}}"
MAS_TRAJECTORY="${4:-${MAS_TRAJECTORY:-}}"
DINO_PATH="${5:-${DINO_PATH:-/home/descfly/chenyu/Dino/dinov2-small}}"
ACTION_NORM="${ACTION_NORM:-}"
STPM_CONFIG="${STPM_CONFIG:-}"
CLIP_PATH="${CLIP_PATH:-}"
STPM_STATE_NORM="${STPM_STATE_NORM:-}"
LOG="${LOG:-/tmp/server_mam_infer_${PORT}.log}"
PY="${PY:-$HOME/miniforge3/envs/starVLA/bin/python}"

usage() {
    echo "Usage: bash run_server.sh [port] <stpm_ckpt> <mam_ckpt> <mas_recording_csv_or_dir> [dino_path]"
    echo "Optional env: ACTION_NORM, STPM_CONFIG, CLIP_PATH, STPM_STATE_NORM, PY"
}

if [ -z "$STPM_CKPT" ] || [ -z "$MAM_CKPT" ] || [ -z "$MAS_TRAJECTORY" ]; then
    usage
    exit 2
fi
[ -f "$STPM_CKPT" ] || { echo "[ERROR] STPM checkpoint not found: $STPM_CKPT"; exit 1; }
[ -f "$MAM_CKPT" ] || { echo "[ERROR] MAM checkpoint not found: $MAM_CKPT"; exit 1; }
[ -e "$MAS_TRAJECTORY" ] || { echo "[ERROR] MAS recording not found: $MAS_TRAJECTORY"; exit 1; }
[ -f "$DINO_PATH/config.json" ] || { echo "[ERROR] DINO model incomplete: $DINO_PATH/config.json"; exit 1; }
[ -z "$ACTION_NORM" ] || [ -f "$ACTION_NORM" ] || { echo "[ERROR] ACTION_NORM not found: $ACTION_NORM"; exit 1; }
[ -z "$STPM_CONFIG" ] || [ -f "$STPM_CONFIG" ] || { echo "[ERROR] STPM_CONFIG not found: $STPM_CONFIG"; exit 1; }
[ -z "$CLIP_PATH" ] || [ -f "$CLIP_PATH/config.json" ] || { echo "[ERROR] CLIP_PATH incomplete: $CLIP_PATH"; exit 1; }
[ -z "$STPM_STATE_NORM" ] || [ -f "$STPM_STATE_NORM" ] || { echo "[ERROR] STPM_STATE_NORM not found: $STPM_STATE_NORM"; exit 1; }

if ss -tlnp 2>/dev/null | grep -q ":$PORT"; then
    echo "[server] stopping existing MAM server on :$PORT"
    pkill -f "server_mam_policy.py.*--port $PORT" 2>/dev/null || true
    sleep 3
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SERVER_ARGS=(
    --stpm-checkpoint "$STPM_CKPT"
    --mam-checkpoint "$MAM_CKPT"
    --mas-trajectory "$MAS_TRAJECTORY"
    --dino-model-path "$DINO_PATH"
    --obs-horizon "${OBS_HORIZON:-2}"
    --pred-horizon "${PRED_HORIZON:-16}"
    --act-horizon "${ACT_HORIZON:-15}"
    --long-backward "${LONG_BACKWARD:-0}"
    --long-forward "${LONG_FORWARD:-16}"
    --policy-hz "${POLICY_HZ:-15}"
    --vision-encoder "${VISION_ENCODER:-dino2}"
    --checkpoint-key "${CHECKPOINT_KEY:-ema_agent}"
    --port "$PORT"
    --idle-timeout -1
)
[ -z "$ACTION_NORM" ] || SERVER_ARGS+=(--action-norm-path "$ACTION_NORM")
[ -z "$STPM_CONFIG" ] || SERVER_ARGS+=(--stpm-config-path "$STPM_CONFIG")
[ -z "$CLIP_PATH" ] || SERVER_ARGS+=(--clip-model-path "$CLIP_PATH")
[ -z "$STPM_STATE_NORM" ] || SERVER_ARGS+=(--stpm-state-norm-path "$STPM_STATE_NORM")

echo "[server] STPM=$STPM_CKPT"
echo "[server] MAM=$MAM_CKPT"
echo "[server] MAS=$MAS_TRAJECTORY"
echo "[server] port=$PORT dino=$DINO_PATH log=$LOG"
nohup "$PY" deployment/model_server/server_mam_policy.py "${SERVER_ARGS[@]}" >"$LOG" 2>&1 &
SERVER_PID=$!

echo "[server] waiting for both models to load (up to 300s)..."
for i in $(seq 1 150); do
    sleep 2
    if ss -tlnp 2>/dev/null | grep -q ":$PORT"; then
        echo "[server] up on :$PORT after ${i}x2s (log: $LOG)"
        exit 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
    fi
done
echo "[ERROR] MAM server failed to start; tail $LOG:"
tail -40 "$LOG"
exit 1
