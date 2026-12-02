# OpenTS: 58 state-of-the-art forecasting models

**State of the art on 58 tasks of the [OpenTS](https://decisionintelligence.github.io/OpenTS/) forecasting
benchmark, across 17 datasets in energy, traffic, environment, economy and health.**

Every time series has its own habits: electricity load repeats every day, traffic shifts within the hour,
economic indicators move on several clocks at once. Instead of one architecture for all of them, our loop
designed a separate architecture for each task. All 58 results are in [`results/sota_tasks.csv`](results/sota_tasks.csv);
the interactive version, where you can click through every architecture, is the [blog page](blog/index.html).

## Four, up close

We release four models with full training code. On all four tasks they beat both the OpenTS leaderboard and
the best entry on the OpenTS foundation-model leaderboard.

| | ETTm1-96 | ETTh2-96 | Weather-192 | CzeLan-720 |
|:---|---:|---:|---:|---:|
| **Ours** | **0.271** | **0.262** | **0.183** | **0.234** |
| Leaderboard #1 | 0.279 · DUET | 0.270 · DUET, TimeKAN | 0.188 · Amplifier, DUET, TimeKAN | 0.242 · xPatch |
| Leaderboard #2 | 0.286 · PDF | 0.273 · SparseTSF | 0.190 · xPatch | 0.252 · DUET |
| Leaderboard #3 | 0.289 · PatchTST, xPatch | 0.274 · PatchTST | 0.191 · HDMixer | 0.257 · Amplifier |
| Best foundation model | 0.284 · ROSE | 0.267 · ROSE | 0.189 · ROSE | 0.253 · TTM |

Test MSE on the OpenTS normalized metric, lower is better. Leaderboards retrieved on October 24, 2026
([multivariate](https://decisionintelligence.github.io/OpenTS/result/forecasting/multivariate/),
[foundation models](https://decisionintelligence.github.io/OpenTS/result/forecasting/foundation/));
full top-10 lists are in [`results/`](results/). Rows list distinct scores; tied methods share a row.

![The four architectures](figures/four_architectures.png)

All four keep DUET's mixture-of-experts shell (router, channel attention, forecast head, loss and training
loop) and replace the two experts the router picks between. Each expert is 64 units wide and reads the last
512 steps of history in its own way:

| File | What the experts do |
|:---|:---|
| [`models/ettm1_h96.py`](models/ettm1_h96.py) | Read the history by day and by half-day; one MLP on top |
| [`models/weather_h192.py`](models/weather_h192.py) | Day and half-day views; an hourly view plus one whole-window token that attends to it |
| [`models/etth2_h96.py`](models/etth2_h96.py) | Split into trend and seasonal parts, read both by week, seasonal attends to trend |
| [`models/czelan_h720.py`](models/czelan_h720.py) | 32-step patches, an MLP and self-attention side by side |

Shared modules are in [`models/blocks.py`](models/blocks.py), training settings in [`configs/`](configs/).

## Patterns across domains

![Views, modules and depth by domain](figures/domain_panel.png)

Energy models follow the daily calendar. Traffic models read short patches: five-minute data leaves only a
day or two of history, too little for a daily cycle. Environment models are the shallowest, economy models
the deepest, and every health model starts by splitting trend from short-term changes. The
[blog page](blog/index.html) discusses each domain.

## Reproduce

Python 3.8, PyTorch 2.4.1 with CUDA 12.4, one NVIDIA GPU (we used an A100-SXM4-40GB).

```bash
pip install -r requirements.txt
bash scripts/setup_third_party.sh      # official DUET code at commit dcc6e67 -> third_party/DUET
# put the data in data/ as described in data/README.md
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task ETTm1_h96    --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task Weather_h192 --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task ETTh2_h96    --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task CzeLan_h720  --seed 2021
```

Each task takes a few to about twenty minutes on an A100. Results go to `runs/<task>_seed2021/results.json`;
expected values are in [`results/expected_results.json`](results/expected_results.json). Training saves a full
checkpoint every epoch; add `--resume` to continue an interrupted run.

ETTm1, Weather and CzeLan reproduce bit for bit with seed 2021. ETTh2 training is not deterministic on GPU:
three reruns with the same seed gave 0.2615, 0.2617 and 0.2655, all below the previous best of 0.270.

The protocol follows OpenTS: official train/validation/test splits (12/4/4 months for ETT, 7:1:2 for Weather
and CzeLan), a StandardScaler fitted on the training split, and stride-1 rolling forecasts over the test split.

**Baselines.** [`baselines/`](baselines/) reruns the leaderboard leaders (DUET on ETTm1, Weather and ETTh2;
xPatch on CzeLan) with the official scripts and hyperparameters.

## Third-party code

`third_party/DUET` is the official DUET / OpenTS benchmark code
([decisionintelligence/DUET](https://github.com/decisionintelligence/DUET), MIT License), fetched at a fixed
commit by `scripts/setup_third_party.sh` and not modified.
