# Data

No data files are included. Put the CSV files below in `data/` with exactly these names; `reproduce.py`
checks their SHA-256 before training.

| File | Used by | Source | SHA-256 |
|---|---|---|---|
| `ETTm1.csv` | ETTm1_h96 | `ETTm1.csv` from the official OpenTS / TFB dataset package (long format: `date,data,cols`) | `a22d0aa469c0e3484c4db9944caa783a6e1155d5d71fc1b6b573076443aa1f41` |
| `Weather.csv` | Weather_h192 | `Weather.csv` from the OpenTS / TFB package (long format) | `7a6cf692e2b19ac7e9ed2d51c48799d4e49aa0013042282c5b1da5239fe65ae5` |
| `CzeLan.csv` | CzeLan_h720 | `CzeLan.csv` from the OpenTS / TFB package (long format) | `b09c1dfa7279eff3aa53c883f0be71ebf2ef58d2980863ec01c38316a4beb15d` |
| `ETTh2_wide.csv` | ETTh2_h96 | Original ETDataset file `ETT-small/ETTh2.csv` (wide format: `date` plus 7 columns), saved as `ETTh2_wide.csv` | `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b` |

- The OpenTS / TFB dataset package is linked (Google Drive / Baidu Drive) from the
  [DUET README](https://github.com/decisionintelligence/DUET); it unpacks to `dataset/forecasting/`.
- `bash scripts/download_etth2.sh` downloads and checks `ETTh2_wide.csv`. It holds the same values as
  `ETTh2.csv` in the OpenTS package, in wide instead of long format; the first 14,400 rows are used, split
  12/4/4 months into train/validation/test as in OpenTS.
- The baselines (`baselines/`) use the OpenTS package as is: `dataset/forecasting/*.csv` and `FORECAST_META.csv`.
