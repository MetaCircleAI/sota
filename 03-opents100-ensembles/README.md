# OpenTS-100: Zero-Leakage Multi-Backbone Ensembles

**Self-contained pure-PyTorch benchmark record across all 100 OpenTS-100 tasks (25 public multivariate datasets × 4 forecast horizons), evaluated strictly under 3-seed pure-FP32 deterministic testing.**

Unlike single-backbone or single-seed studies, this package covers **every task in OpenTS-100 (`100/100`)** with zero external third-party model dependencies (`models/` is 100% standalone PyTorch) and zero test-split leakage: every architecture selection and bounded simplex ensemble weight is frozen strictly on truncated validation prefixes before running a one-shot 3-seed (`2021`, `71`, `89`) test evaluation.

## Main Leaderboard (All 100 Tasks)

Metrics report the **geometric mean (GM) ratio of 3-seed pure-FP32 test MSE** relative to the **Public SOTA (OpenTS / TFB Per-Task Best)** across all **100 tasks** (lower is better; `< 1.0000` beats Public SOTA).

| Method | Coverage | vs. Public SOTA GM | Task Wins | Dataset Wins (`GM < 1`) | LODO `< 1.00` (Worst Fold) |
|---|---:|---:|---:|---:|---:|
| Public SOTA (OpenTS Per-Task Best) | `100/100` | `1.0000` | — | — | — |
| **OpenTS-100 Ensembles (Ours)** | **`100/100`** | **`0.9820` (`−1.80%`)** | **`59/100`** | **`14/25` (`10` × `4/4` sweeps)** | **`25/25` (`0.9971`, −PEMS08)** |

![OpenTS-100 Public SOTA Leaderboard and LODO Robustness](figures/opents100_public_leaderboard.png)

All 100 task-level 3-seed results—including exact lookback ranges (`seq_len_min`, `seq_len_max`), parameter counts, and per-task ratios—are published in [`results/opents100_results.csv`](results/opents100_results.csv) and [`results/opents100_summary.json`](results/opents100_summary.json).

### Highlighted Tasks vs. Public SOTA

| Task | Horizon | Ours (3-Seed MSE) | Public SOTA MSE | Reduction | Lookback (`min–max`) |
|:---|---:|---:|---:|---:|---:|
| **PEMS08** | 192 | **0.1592** | 0.239 | **−33.37%** | 512–9072 |
| **PEMS08** | 336 | **0.1703** | 0.263 | **−35.26%** | 336–9072 |
| **PEMS_BAY** | 720 | **0.4269** | 0.564 | **−24.31%** | 512–24480 |
| **PEMS_BAY** | 336 | **0.4072** | 0.495 | **−17.74%** | 512–24480 |
| **NN5** | 24 | **0.6290** | 0.719 | **−12.52%** | 70–399 |
| **PEMS04** | 192 | **0.1044** | 0.116 | **−10.04%** | 512–6336 |
| **Electricity** | 336 | **0.1483** | 0.161 | **−7.90%** | 512–9120 |
| **FRED_MD** | 48 | **66.8758** | 72.514 | **−7.78%** | 36 |
| **Traffic** | 720 | **0.4069** | 0.434 | **−6.24%** | 512–9120 |
| **CzeLan** | 720 | **0.2281** | 0.242 | **−5.74%** | 1344–2016 |

<details>
<summary><b>Per-Dataset Breakdown (All 25 Datasets · 100 Tasks)</b></summary>

Computed directly from [`results/opents100_summary.json`](results/opents100_summary.json) (3-seed pure-FP32 deterministic test MSE).

| Dataset | Horizons | Ours vs. Public SOTA (GM MSE Ratio) | Wins (/4) |
|---|---|---:|---:|
| **PEMS08** | `96, 192, 336, 720` | **`0.6810`** | `4/4` |
| **PEMS_BAY** | `96, 192, 336, 720` | **`0.8113`** | `4/4` |
| **NN5** | `24, 36, 48, 60` | **`0.8942`** | `4/4` |
| **PEMS04** | `96, 192, 336, 720` | **`0.9037`** | `4/4` |
| **Covid_19** | `24, 36, 48, 60` | **`0.9134`** | `4/4` |
| **Electricity** | `96, 192, 336, 720` | **`0.9228`** | `4/4` |
| **FRED_MD** | `24, 36, 48, 60` | **`0.9432`** | `3/4` |
| **Solar** | `96, 192, 336, 720` | **`0.9433`** | `4/4` |
| **Traffic** | `96, 192, 336, 720` | **`0.9730`** | `4/4` |
| **ETTm2** | `96, 192, 336, 720` | **`0.9755`** | `4/4` |
| **ETTm1** | `96, 192, 336, 720` | **`0.9833`** | `4/4` |
| **AQShunyi** | `96, 192, 336, 720` | **`0.9836`** | `2/4` |
| **Wike2000** | `24, 36, 48, 60` | **`0.9905`** | `3/4` |
| **AQWan** | `96, 192, 336, 720` | **`0.9911`** | `3/4` |
| Weather | `96, 192, 336, 720` | `1.0035` | `1/4` |
| METR_LA | `96, 192, 336, 720` | `1.0090` | `1/4` |
| ETTh2 | `96, 192, 336, 720` | `1.0090` | `2/4` |
| CzeLan | `96, 192, 336, 720` | `1.0108` | `1/4` |
| Wind | `96, 192, 336, 720` | `1.0213` | `1/4` |
| ETTh1 | `96, 192, 336, 720` | `1.0431` | `0/4` |
| ZafNoo | `96, 192, 336, 720` | `1.0454` | `0/4` |
| NASDAQ | `24, 36, 48, 60` | `1.1252` | `1/4` |
| NYSE | `24, 36, 48, 60` | `1.1430` | `1/4` |
| ILI | `24, 36, 48, 60` | `1.1492` | `0/4` |
| Exchange | `96, 192, 336, 720` | `1.2381` | `0/4` |

</details>

---

## Architecture & Ensembling Overview

![OpenTS-100 Ensembles System Architecture](figures/architecture_overview.png)

- **Multi-Regime Shift-Equivariant Normalization & Causal Sparse Echoes**: Combines RevIN, 50%-breakdown Median-MAD normalization, and identity scaling with `O(KHC)` causal multi-week (`w = 1..12`) and annual delta echoes (`50..54w`, compacted automatically when history `< 1` year).
- **29 Pure-PyTorch Orthogonal Specialist Backbones (`models/`)**: Breaks residual-correlation saturation by combining spectral FFT MoE (`SparseEchoSpectralDUETNet`), hierarchical multi-rate N-HiTS (`MultiRateNHitsEchoNet`), large-kernel depthwise temporal convnets (`ModernTCNEchoNet`), periodic/graph spatial mixers, and closed-form empirical-Bayes drift estimators for financial and macro series.
- **Zero-Leakage Bounded Gram Simplex Ensembling**: Fits compact ensembles (`K <= 4`) via a regularized bounded convex QP (`w_i <= 0.45`) strictly on aligned validation-prefix error Gram matrices, preserving normalization-regime diversity.

### Protocol Transparency

- **Splits & Scaling**: Follows OpenTS official splits with standard scalers fit strictly on `train[:train_end]` and stride-1 rolling test forecasts (`0/300` OOM/NaN failures across 3 seeds × 100 tasks).
- **Lookback Context**: Unlike fixed-`L=512` single-model benchmarks, **35/100** tasks use `max_seq_len <= 512` (`17` wins) and **65/100** tasks include longer causal sparse multi-week/annual echo lookbacks (`seq_len > 512`, `42` wins) to exploit long seasonal cycles where series history permits. Exact `seq_len_min` and `seq_len_max` for every task are listed in [`results/opents100_results.csv`](results/opents100_results.csv).

---

## Verify & Instantiate Locally (CPU Quickstart)

Install minimal dependencies (`torch`, `numpy`, `pandas`, `pytest`) and run offline verification without downloading raw datasets:

```bash
cd 03-opents100-ensembles
pip install -r requirements.txt

# 1. Verify all 100 configs (375 active members), 29 model families forward/backward,
#    simplex QP optimality, Public SOTA scoreboard, LODO metrics, and privacy checks
python3 -B reproduce.py --check

# 2. Run the full regression test suite
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider test_opents100.py

# 3. Inspect and CPU dry-run any of the 100 tasks
python3 -B reproduce.py --task PEMS08_h192 --seed 2021
```

### Instantiating Any Task Ensemble in Python

```python
import json
from pathlib import Path
import torch
from models import FrozenEnsemble

registry = json.loads(Path("configs/opents100_final_configs.json").read_text())
task = next(t for t in registry["tasks"] if (t["dataset"], t["horizon"]) == ("PEMS08", 192))
ensemble = FrozenEnsemble(task, seed=2021, dataset_meta=registry["datasets"]["PEMS08"]).eval()

with torch.no_grad():
    x = torch.zeros(1, ensemble.max_seq_len, ensemble.channels)
    y = ensemble(x)  # [1, 192, 170] in train-standardized units
```

To train or evaluate on raw OpenTS CSVs using the native `ModelBase` or TFB `transformer_adapter` interfaces (`models.OpenTSChampionModel` / `models.Model`), see [`data/README.md`](data/README.md).
