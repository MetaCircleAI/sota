#!/usr/bin/env bash
# Official OpenTS leaderboard-first models, run with the official scripts and
# hyper-parameters from the DUET repository (third_party/DUET, commit dcc6e67).
# Requires the OpenTS dataset package in third_party/DUET/dataset/forecasting/
# and `pip install -r third_party/DUET/requirements.txt`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SEED="${SEED:-2021}"
cd "$ROOT/third_party/DUET"
export PYTHONPATH="$PWD"

# ETTm1, horizon 96 — DUET (scripts/multivariate_forecast/ETTm1_script/DUET.sh)
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "ETTm1.csv" --strategy-args '{"horizon": 96}' --model-name "duet.DUET" --model-hyper-params '{"CI": 1, "batch_size": 64, "d_ff": 512, "d_model": 512, "dropout": 0.5, "e_layers": 1, "factor": 3, "fc_dropout": 0.2, "horizon": 96, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 1, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 512}' --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 --seed "$SEED" --save-path "$ROOT/baselines/results/ETTm1_h96_DUET"

# Weather, horizon 192 — DUET (scripts/multivariate_forecast/Weather_script/DUET.sh)
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Weather.csv" --strategy-args '{"horizon": 192}' --model-name "duet.DUET" --model-hyper-params '{"CI": 1, "batch_size": 256, "d_ff": 512, "d_model": 512, "e_layers": 2, "factor": 3, "horizon": 192, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 1, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 336}' --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 --seed "$SEED" --save-path "$ROOT/baselines/results/Weather_h192_DUET"

# ETTh2, horizon 96 — DUET (scripts/multivariate_forecast/ETTh2_script/DUET.sh)
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "ETTh2.csv" --strategy-args '{"horizon": 96}' --model-name "duet.DUET" --model-hyper-params '{"CI": 1, "batch_size": 32, "d_ff": 512, "d_model": 256, "dropout": 0.15, "e_layers": 1, "factor": 3, "horizon": 96, "k": 2, "loss": "MAE", "lr": 0.0001, "lradj": "type1", "n_heads": 1, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 512}' --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 --seed "$SEED" --save-path "$ROOT/baselines/results/ETTh2_h96_DUET"

# CzeLan, horizon 720 — xPatch (scripts/multivariate_forecast/CzeLan_script/xPatch.sh)
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "CzeLan.csv" --strategy-args '{"horizon": 720}' --model-name "xpatch.xPatch" --model-hyper-params '{"alpha": 0.3, "batch_size": 64, "beta": 0.3, "enc_in": 7, "horizon": 720, "lr": 0.0001, "lradj": "sigmoid", "norm": true, "seq_len": 512}' --gpus 0 --num-workers 1 --timeout 60000 --seed "$SEED" --save-path "$ROOT/baselines/results/CzeLan_h720_xPatch"

python "$ROOT/baselines/read_results.py" "$ROOT/baselines/results"
