#!/usr/bin/env bash
# Build trainer-ready parquets (trainer_data/{train,eval}.parquet) from dataset/{train,eval}.parquet.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT:$ROOT/omniplexrl:${PYTHONPATH:-}" python omniplexrl/data/pack_unified.py "$@"
