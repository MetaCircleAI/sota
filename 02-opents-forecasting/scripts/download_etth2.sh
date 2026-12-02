#!/usr/bin/env bash
# Original ETDataset ETTh2 CSV (wide format: date + 7 columns), used by our ETTh2 model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/data"
curl -L -o "$ROOT/data/ETTh2_wide.csv" https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv
echo "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b  $ROOT/data/ETTh2_wide.csv" | sha256sum -c -
