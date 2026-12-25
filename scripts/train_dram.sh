#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:-WN18RR}
if (( $# )); then shift; fi
exec python -u main.py --task "$task" "$@" --no-use-brnq
