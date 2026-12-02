# Leaderboard baselines

`run_baselines.sh` reruns the OpenTS leaderboard leader on each of the four tasks, using the official scripts
and hyperparameters from the DUET repository (commit `dcc6e67`, fetched to `third_party/DUET`):

| Task | Leaderboard #1 | Official script |
|---|---|---|
| ETTm1, horizon 96 | DUET | `scripts/multivariate_forecast/ETTm1_script/DUET.sh` |
| Weather, horizon 192 | DUET | `scripts/multivariate_forecast/Weather_script/DUET.sh` |
| ETTh2, horizon 96 | DUET | `scripts/multivariate_forecast/ETTh2_script/DUET.sh` |
| CzeLan, horizon 720 | xPatch | `scripts/multivariate_forecast/CzeLan_script/xPatch.sh` |

```bash
bash scripts/setup_third_party.sh
# unpack the OpenTS dataset package into third_party/DUET/dataset/forecasting/
pip install -r third_party/DUET/requirements.txt
SEED=2021 CUDA_VISIBLE_DEVICES=0 bash baselines/run_baselines.sh
```

Results are `mse_norm`, the same normalized MSE as the OpenTS leaderboard. `read_results.py` reads them
directly from the result archives; if `run_benchmark.py` fails while writing its final report, the archives
are already written and the numbers are unaffected.
