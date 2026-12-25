#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?Usage: bash scripts/eval.sh CHECKPOINT TASK}
task=${2:?Specify WN18RR or FB15k237}
shift 2
exec python -u evaluate.py --task "$task" --eval-model-path "$checkpoint" "$@"
