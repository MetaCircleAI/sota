# SuperMimic: a humanoid that learns to move in 16 minutes

[SuperMimic](https://arxiv.org/abs/2610.28480) teaches a Unitree G1 humanoid robot to copy human motion.
It first learns a world model of the robot, then trains the robot's policy inside that model. On one
H100 it needs about **3 hours** to reach its target score on all 129,487 motions.

With the policy architecture our loop found, a faster optimizer and some engineering, the same target
now takes **16.08 minutes**.

![The same clip, tracked by the original policy and by ours](figures/tracking.jpg)

## The numbers

Time for one H100 to reach SuperMimic's target (0.9363 normalized return on the full motion library):

| Policy | Time | Parameters |
|:---|---:|---:|
| SuperMimic, as in the paper | about 3 h | 9.12 M |
| SuperMimic policy, with our engineering | about 65 min | 9.12 M |
| **Our policy**, same engineering | **27.57 min** | **1.67 M** |
| **Our policy**, plus the Muon optimizer | **16.08 min** | **1.67 M** |

The architecture alone, with everything else held fixed, cuts the time from 65 to 27.6 minutes.

## What changed

The original policy squeezes the next 10 frames of target motion into a single 32-number summary
before it has even looked at what the robot is doing right now.

Ours does it the other way around. The 10 target frames and the robot's last 10 frames become 20
tokens that look at each other in one attention layer. Only then does each group get refined and the
action read out. The policy is also five times smaller.

![The original policy and ours](figures/architecture.png)

## Run it

The code, the rules and every record live in the
[SuperMimic Speedrun](https://github.com/MetaCircleAI/supermimic-speedrun) repository:

- [How to run the current record](https://github.com/MetaCircleAI/supermimic-speedrun#run-the-current-record)
- [The policy code](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/train/runtime/policy_dag.py)
- Records with logs, checkpoints and per-motion results:
  [16.08 min](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/records/2026-11-26_joint_muon/README.md) ·
  [27.57 min](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/records/2026-11-09_joint_adam/README.md)
- [The rules](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/RULES.md), if you want to try to beat it

## Read more

[How Much Better Can World Models Get by Changing Only the Architecture?](https://metacircleai.github.io/better-world-models/)
