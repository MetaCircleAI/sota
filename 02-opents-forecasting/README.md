# OpenTS: 58 state-of-the-art forecasting models

**Blog:** [58 state-of-the-art time-series forecasting models](https://metacircleai.github.io/sota/02-opents-forecasting/blog/), an interactive page where you can click through every architecture

Every time series has its own habits. Electricity load repeats every day. Traffic shifts within the hour.
Economic indicators move on several clocks at once. A single forecasting architecture has to compromise
between all of them.

Our loop does not compromise: it designs a separate architecture for each task. On the
[OpenTS](https://decisionintelligence.github.io/OpenTS/) benchmark, that gave state-of-the-art results on
**58 tasks across 17 datasets**, from power grids and road traffic to exchange rates and flu season.

![58 OpenTS tasks at state of the art](figures/opents58_bars.png)

**Figure 1.** Each bar is one task (dataset and forecast horizon), grouped by domain. Its height is how much
lower our test error is than the best public result; light bars tie it to three decimals.

All 58 results are in [`results/sota_tasks.csv`](results/sota_tasks.csv).

## Four models, released in full

We release the code for four of them. Each beats the whole OpenTS leaderboard and every foundation model
OpenTS lists, including ones fine-tuned on the same data.

| | ETTm1-96 | ETTh2-96 | Weather-192 | CzeLan-720 |
|:---|---:|---:|---:|---:|
| **Ours** | **0.271** | **0.262** | **0.183** | **0.234** |
| Leaderboard #1 | 0.279 · DUET | 0.270 · DUET, TimeKAN | 0.188 · Amplifier, DUET, TimeKAN | 0.242 · xPatch |
| Leaderboard #2 | 0.286 · PDF | 0.273 · SparseTSF | 0.190 · xPatch | 0.252 · DUET |
| Leaderboard #3 | 0.289 · PatchTST, xPatch | 0.274 · PatchTST | 0.191 · HDMixer | 0.257 · Amplifier |
| Best foundation model | 0.284 · ROSE | 0.267 · ROSE | 0.189 · ROSE | 0.253 · TTM |

<sub>Test MSE, lower is better. Leaderboards as of October 24, 2026
([standard](https://decisionintelligence.github.io/OpenTS/result/forecasting/multivariate/),
[foundation models](https://decisionintelligence.github.io/OpenTS/result/forecasting/foundation/));
full top-10 lists are in [`results/`](results/).</sub>

![The four architectures](figures/four_architectures.png)

**Figure 2.** The four released architectures. Purple boxes are the parts our loop chose; the gray box is
the DUET design they all share.

All four keep most of DUET's design and change only the two "experts" its router picks between. What
differs is how each expert reads the last 512 steps of history.

Most of them read it **by the clock**: instead of cutting the window into consecutive chunks, they put the
values from the same time of day, one from each of the last few days, into one token. That lets the model
compare this morning directly with every morning before it.

| Model | How it reads the history |
|:---|:---|
| [ETTm1](models/ettm1_h96.py) | By day and by half-day. One small MLP on top is all it needs. |
| [Weather](models/weather_h192.py) | By day, half-day and hour, plus one token that summarizes the whole window. |
| [ETTh2](models/etth2_h96.py) | Splits off the slow trend first, then reads both parts a week at a time. |
| [CzeLan](models/czelan_h720.py) | Ignores the clock: 32-step chunks, with an MLP and attention side by side. |

## What each domain asks for

Look at all the architectures together and the loop's choices line up with the domain:

![Views, modules and depth by domain](figures/domain_panel.png)

**Figure 3.** For each domain: how many models read the history by cycles, by chunks, or split off the trend;
how many modules a model uses on average; and how deep its modules stack.

- **Energy runs on the calendar.** Most models read the history day by day.
- **Traffic stays local.** Five-minute data leaves only a day or two of history, so the models read short
  chunks and never use a daily cycle.
- **Environment needs the right view, and little else.** The shallowest models of any domain.
- **Economy stacks things up.** Markets move on several clocks at once; these are the deepest models.
- **Health splits, then stops.** Every model separates the slow epidemic wave from day-to-day noise, then
  adds almost nothing.

The [blog page](https://metacircleai.github.io/sota/02-opents-forecasting/blog/) goes through each one.

## Run it yourself

You need Python 3.8, PyTorch 2.4.1 with CUDA 12.4 and one NVIDIA GPU (we used an A100).

**1. Install**

```bash
pip install -r requirements.txt
bash scripts/setup_third_party.sh      # fetches the official DUET code into third_party/DUET
```

**2. Get the data.** Put the four CSV files in `data/`, as described in [`data/README.md`](data/README.md).

**3. Train and evaluate**

```bash
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task ETTm1_h96    --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task Weather_h192 --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task ETTh2_h96    --seed 2021
CUDA_VISIBLE_DEVICES=0 python reproduce.py --task CzeLan_h720  --seed 2021
```

Each task takes a few to about twenty minutes on an A100. The score lands in
`runs/<task>_seed2021/results.json`; compare it with [`results/expected_results.json`](results/expected_results.json).
If a run is interrupted, add `--resume` to continue from the last epoch.

ETTm1, Weather and CzeLan reproduce exactly. ETTh2 varies a little between runs on GPU: three reruns gave
0.2615, 0.2617 and 0.2655, all below the previous best of 0.270.

To rerun the leaderboard leaders on the same tasks, see [`baselines/`](baselines/).

---

<sub>Evaluation follows OpenTS: official train/validation/test splits, a scaler fitted on the training split,
and rolling forecasts over the whole test split. `third_party/DUET` is the official DUET code
([MIT License](https://github.com/decisionintelligence/DUET)), fetched at a fixed commit and not modified.</sub>
