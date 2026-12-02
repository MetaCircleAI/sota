# SuperMimic: a humanoid motion tracker in 16 minutes

**Matching SuperMimic's 3-hour training on one H100 now takes 16.08 minutes.**

[SuperMimic](https://arxiv.org/abs/2610.28480) teaches a Unitree G1 humanoid to track human motion
through a differentiable world model. Its policy is a plain MLP. Our loop replaced it with a small
token policy, and with that policy the [SuperMimic Speedrun](https://github.com/MetaCircleAI/supermimic-speedrun)
reaches the paper's 3-hour return (0.9363 on all 129,487 BONES-SEED motions) in 16.08 minutes.

![The same clip tracked by the original MLP policy and by our policy](figures/tracking.jpg)

## Result

Single H100, full-library evaluation of the final checkpoint.

| Policy | Time to 0.9363 return | Parameters |
|:---|---:|---:|
| SuperMimic paper (MLP, original recipe) | ~3 h | 9.12 M |
| Uni-SuperMimic MLP, same engineering as below | ~65 min | 9.12 M |
| **Ours, Adam** | **27.57 min** | **1.67 M** |
| **Ours, Muon** | **16.08 min** | **1.67 M** |

## The architecture

The original policy first compresses the next 10 reference frames into a 32-dimensional code, then
decodes it together with the flattened observation history. Ours turns the 10 reference frames and
the 10 history frames into 20 tokens, lets them attend to each other in one joint attention layer,
refines each group with its own SwiGLU, and reads the action out of all tokens.

![Original policy versus ours](figures/architecture.png)

## Code and reproduction

Everything needed to rerun the records lives in the speedrun repository:

- Policy: [`train/runtime/policy_dag.py`](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/train/runtime/policy_dag.py)
  and its graph [`train/candidate_spec.json`](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/train/candidate_spec.json)
- Run the current record: [instructions](https://github.com/MetaCircleAI/supermimic-speedrun#run-the-current-record)
- Records with logs, checkpoints and per-clip results:
  [16.08 min](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/records/2026-11-26_joint_muon/README.md),
  [27.57 min](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/records/2026-11-09_joint_adam/README.md)
- Rules: [RULES.md](https://github.com/MetaCircleAI/supermimic-speedrun/blob/main/RULES.md)

## Read more

Blog post: [How Much Better Can World Models Get by Changing Only the Architecture?](https://metacircleai.github.io/better-world-models/)
