# MetaCircle AI · SOTA

We are building an unconventional "RSI" loop that automatically (or semi-automatically) improves model
architectures.

What makes it different: no agent proposes architectures one at a time. The loop generates them fully
automatically, trains them, and keeps the ones that win.

This repository collects what it has found. Over the next 30 days we are releasing our state-of-the-art
results here, one folder per result: what we beat, by how much, what the new architecture looks like, and
how to run it yourself.

<!-- hero image: results grid with locked slots (to be added) -->

| # | Result | In one line |
|---:|:---|:---|
| 1 | [SuperMimic Speedrun](01-supermimic-speedrun/) | A humanoid robot learns 129,487 human motions. What took 3 hours on one GPU now takes 16 minutes. |
| 2 | [OpenTS forecasting](02-opents-forecasting/) | State of the art on 58 forecasting tasks, from power grids and road traffic to exchange rates and flu season. |

More are on the way.

---

Code is released under the [Apache License 2.0](LICENSE). Third-party code keeps its own license, noted in each folder.
