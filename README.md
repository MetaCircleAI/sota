# MetaCircle AI · SOTA

We are building a different kind of "RSI" loop: one that automatically (or semi-automatically) improves
model architectures. This repository collects its state-of-the-art results, one folder per result, as we
release them.

<!-- hero image: results grid with locked slots (to be added) -->

| # | Result | Domain | Headline | Released |
|---:|:---|:---|:---|:---|
| 1 | [SuperMimic Speedrun](01-supermimic-speedrun/) | Humanoid control | Matches SuperMimic's 3-hour training in **16.08 min** on one H100 | 2026-11 |
| 2 | [OpenTS forecasting](02-opents-forecasting/) | Time series | State of the art on **58 tasks** across 17 datasets | 2026-12 |

More results are on the way.

## What each folder contains

- `README.md`: the result, how it compares with the best public numbers, and what the architecture does
- the code to train and evaluate the released models, or a link to where it lives
- `figures/`, and where available a blog post

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Third-party code keeps its own license, noted in each folder.
