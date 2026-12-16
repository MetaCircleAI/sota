# MetaCircle AI · SOTA

We are building an unconventional "RSI" loop that automatically (or semi-automatically) improves model
architectures. What makes it different: we don't need an agent to propose architectures one by one. The
architectures are generated fully automatically.

This repository collects what it has found. Over the next 30 days we are releasing our state-of-the-art
results here, one folder per result: what we beat, by how much, what the new architecture looks like, and
how to run it yourself.

<!-- hero image: results grid with locked slots (to be added) -->

| # | Result | In one line | Blog |
|---:|:---|:---|:---|
| 1 | [SuperMimic Speedrun](01-supermimic-speedrun/) | A humanoid robot learns 129,487 human motions. What took 3 hours on one GPU now takes 16 minutes. | [Read →](https://metacircleai.github.io/better-world-models/) |
| 2 | [OpenTS forecasting](02-opents-forecasting/) | State of the art on 58 forecasting tasks, from power grids and road traffic to exchange rates and flu season. | [Read →](https://metacircleai.github.io/sota/02-opents-forecasting/blog/) |
| 3 | [OpenTS-100 ensembles](03-opents100-ensembles/) | Full 100-task OpenTS-100 benchmark (25 datasets, 3-seed FP32, pure PyTorch): `0.9820` GM (`−1.80%`) vs. Public SOTA, `59/100` wins, `25/25` LODO `< 1.00`. | — |

More are on the way.

---

Code is released under the [Apache License 2.0](LICENSE). Third-party code keeps its own license, noted in each folder.
