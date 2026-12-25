#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:?Specify WN18RR or FB15k237}
shift
exec python -u main.py --task "$task" "$@" --use-brnq
