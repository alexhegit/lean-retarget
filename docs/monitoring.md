# Monitoring a training

```bash
uv run --no-sync tensorboard --logdir /path/to/run/training_logs --host 127.0.0.1 --port 7864
```

Open `http://127.0.0.1:7864`; on a remote machine, forward the port first. A final summary is written to `training_logs/flashsac_summary.json`.

These numbers describe the policy while it is learning, with exploration noise and randomization. They are not benchmark scores.

## What to look at

| Metric | Meaning |
| --- | --- |
| `Episode/full_success_rate` | **The best indicator of progress.** The share of episodes that start at the beginning and reach the end without failing |
| `Episode/full_completion_fraction` | How far these episodes get on average |
| `Episode/success_rate` | The same for ordinary episodes, which start anywhere and usually last 5 seconds. They are easier, so the value is higher |
| `Diagnostics/Episode/*` | Why episodes fail |
| `Train/Tracking/*` | Errors of the objects and hands |
| `RewardStep/*` | The parts of the reward |
| `Train/Control/*`, `Policy/*`, `Loss/*` | Control, policy and optimization statistics |
| `Sampling/*` | Where in the demonstration episodes start |
| `Perf/*` | Time per iteration |
| `Numerics/*` | Simulation faults, see below |

- About 10% of the episodes are full episodes (`reset.full_sequence_probability`).
- A success rate counts only episodes that ended in the logging window. `Episode/full_completed_count` and `Episode/completed_count` give their number; with few episodes, the rate is noisy.
- Success rates of ordinary episodes are comparable only between runs with the same episode length and start sampling.
- The horizontal axis is the training iteration. The same metrics under `ByStep/` use the number of simulated steps over all environments, which is better for comparing different settings.

## Simulation faults

If the simulation of an environment produces invalid numbers, that environment is ended with zero reward and reset, and the others continue. `Numerics/bad_env_count` and `Numerics/bad_transition_fraction` count these cases; occasional ones are harmless. The training stops if an environment is still invalid after a reset (`Numerics/reset_nonfinite_count`), or if the inputs themselves are invalid.

The state at the first fault is saved to `training_logs/numerical_failures/` of the run, and the console prints the path.

## Finding the difficult part of a demonstration

Segment diagnostics record how often episodes fail at each point in the demonstration. They are available with the start sampling method [`success_guided_sampling`](training-options.md#where-episodes-start), but not with the default one, and controlled by its setting `diagnostics.segment_diagnostics`. They are written to `training_logs/segment_diagnostics/`. To plot them:

```bash
uv run --no-sync python scripts/plot_segment_diagnostics.py \
  /path/to/run/training_logs/segment_diagnostics \
  --max-iteration 1000 --bin-seconds 1 --min-count 20
```

| Plot | Shows |
| --- | --- |
| `plots/start_success.png` | The success rate by **start** time. After the dashed line, less time remains than a normal episode lasts, so success is easier |
| `plots/failure_location.png` | The failure rate by the time at which the failure **happens** |

Gray means too few samples. Without `--max-iteration`, the plots cover the whole training. The policy changes during a recording window, so the plots do not describe one checkpoint.

<details>
<summary>Fields of the <code>window-*.npz</code> files</summary>

| Field | Meaning |
| --- | --- |
| `start_success_count`, `start_failure_count`, `start_censored_count` | Finished episodes by start frame. Censored episodes were cut off without a result and do not count in the success rate |
| `success_guided_sampling_success_rate`, `success_guided_sampling_sample_count` | The recent results stored in the sampler; NaN for frames not visited yet |
| `visit_count`, `failure_count` | Steps and failures by frame. The first dimension separates ordinary from full episodes |
| `failure_reason_count` | Failures by episode type, reason and frame, with the names in `failure_reasons`. One failure can have several reasons |
| `reference_time_s` | Time of each frame |
| `success_horizon_steps` | Length of an ordinary episode in steps; -1 means until the end of the demonstration |

Each file covers one logging window and gives the simulated steps and the iteration at its end (-1 before learning starts).

</details>
