#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ACCELERATOR_LABEL=a800
exec bash "${ROOT_DIR}/franka_train/launch_mamwater_pose0p01_abs6d_a10x8_20260903.sh"
