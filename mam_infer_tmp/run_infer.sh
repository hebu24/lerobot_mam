#!/usr/bin/env bash
# Usage: bash run_infer.sh [DRY]
set -eo pipefail

DRY=0
for arg in "$@"; do
    case "$arg" in
        DRY) DRY=1 ;;
        *) echo "Usage: bash run_infer.sh [DRY]"; exit 1 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUC_HOST="${NUC_HOST:-101.6.90.111}"
NUC_PORT="${NUC_PORT:-4242}"
POLICY_HOST="${POLICY_HOST:-127.0.0.1}"
POLICY_PORT="${POLICY_PORT:-10099}"
OUTDIR="${OUTDIR:-$ROOT/rollouts}"
STATE_NORM="${STATE_NORM:-}"
PY="${PY:-$HOME/miniforge3/envs/starVLA/bin/python}"

[ "$DRY" -eq 1 ] && NUC_HOST=127.0.0.1
ok(){ echo -e "\e[32m[OK]\e[0m $1"; }
err(){ echo -e "\e[31m[ERROR]\e[0m $1"; }

if ss -tlnp 2>/dev/null | grep -q ":$POLICY_PORT"; then
    ok "MAM policy server on :$POLICY_PORT"
else
    err "MAM server not on :$POLICY_PORT — start run_server.sh first"
    exit 1
fi
[ -z "$STATE_NORM" ] || [ -f "$STATE_NORM" ] || { err "STATE_NORM not found: $STATE_NORM"; exit 1; }
if [ "$DRY" -eq 0 ]; then
    timeout 5 bash -c "echo >/dev/tcp/$NUC_HOST/$NUC_PORT" 2>/dev/null && ok "NUC reachable" \
        || { err "NUC $NUC_HOST:$NUC_PORT unreachable"; exit 1; }
fi

TS=$(date +%Y%m%d_%H%M%S)
if [ "$DRY" -eq 1 ]; then MODE=dry; else MODE=live; fi
mkdir -p "$OUTDIR"
N=0
while [ -d "$OUTDIR/rollout$(printf %03d "$N")" ]; do N=$((N+1)); done
ROLLOUT="$OUTDIR/rollout$(printf %03d "$N")"

cd "$ROOT"
export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
CLIENT_ARGS=(
    --nuc_host "$NUC_HOST" --nuc_port "$NUC_PORT"
    --policy_host "$POLICY_HOST" --policy_port "$POLICY_PORT"
    --max_steps "${MAX_STEPS:-500}"
    --cadence_hz 15.0 --execution_steps "${EXECUTION_STEPS:-8}"
    --controller_frequency 200.0 --robot_action_latency 0.20
    --max_waypoint_speed 2.0 --latency_aware_ts
    --wrist_camera_latency 0.084 --third_camera_latency 0.08
    --proprioceptive_latency 0.0003 --gripper_obs_latency 0.00003
    --max_camera_sync_error 0.020
    --gripper_feedback_mode live
    --gripper_state_encoding legacy_closedness
    --outdir "$ROLLOUT"
)
[ "$DRY" -eq 0 ] || CLIENT_ARGS+=(--dry_run)
[ -z "$STATE_NORM" ] || CLIENT_ARGS+=(--state_norm_path "$STATE_NORM")

echo "[infer] mode=$MODE policy=$POLICY_HOST:$POLICY_PORT nuc=$NUC_HOST rollout=$ROLLOUT"
set +e
"$PY" -u scripts/tools/descfly_infer_mam.py "${CLIENT_ARGS[@]}" 2>&1 \
    | tee "$OUTDIR/infer_${TS}_${MODE}.txt"
EXIT=${PIPESTATUS[0]}
set -e
[ "$EXIT" -eq 0 ] && ok "done: $ROLLOUT" || err "exit $EXIT — see infer_${TS}_${MODE}.txt"
exit "$EXIT"
