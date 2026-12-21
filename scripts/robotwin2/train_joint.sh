#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export JOINT=true
exec bash "${SCRIPT_DIR}/train_action.sh" "$@"
