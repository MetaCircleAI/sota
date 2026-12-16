# Data

No dataset CSV files are committed to this repository.

## Obtaining the OpenTS-100 Datasets

All 25 multivariate forecasting datasets follow the official [OpenTS / TFB](https://decisionintelligence.github.io/OpenTS/) benchmark package (`dataset/forecasting/*.csv` and `FORECAST_META.csv`):

- Download links (Google Drive / Baidu Drive) are maintained on the [OpenTS / DUET repository](https://github.com/decisionintelligence/DUET).
- Place the unpacked forecasting CSVs under `data/` (or pass `--data-dir <path>` when running training/evaluation via `models.OpenTSChampionModel`).

## Split & Standardization Protocol

- Every dataset uses the official OpenTS train / validation / test split (`12/4/4` months for ETT hourly/minute series; standard OpenTS chronological splits for all other series). Exact `train_end`, `val_end`, `length`, `channels`, and `horizons` for all 25 datasets are recorded in `configs/opents100_final_configs.json`.
- Standard scalers (`mean`, `std`) are fit strictly on `train[:train_end]`.
- Ensemble selection and simplex weight fitting read strictly truncated validation prefixes (`[:val_end]`), verified by `validation_data_sha256` inside `configs/opents100_final_configs.json`. Test splits are evaluated once per seed (`2021`, `71`, `89`) in pure FP32 deterministic CUDA mode.
