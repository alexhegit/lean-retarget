# Training options

This page explains what you can change in RL tracking and when it is useful. For how to pass a setting, see [starting a training](training.md#starting-a-training). All settings and their defaults are in [rl_train.yaml](../conf/stage/rl_train.yaml) and [flashsac.yaml](../conf/stage/rl_train/training/flashsac.yaml), with comments.

Names below are relative to `rl_train`. For example, `task.reward.constant_baseline` stands for `rl_train.task.reward.constant_baseline`.

## Rewards and failures

An episode fails when one of these limits is exceeded (`task.termination`; turn one off with `enabled=false`):

| Group | Limit | Default |
| --- | --- | --- |
| `object_tracking` | Object position, orientation, joint angle | 5 cm, 30°, 30° |
| `hand_tracking` | Any fingertip or wrist away from the kinematic reference | 5 cm, 10 cm |
| | Any wrist rotated away from the reference | 45° |
| `table_contact` | Contact force between a fingertip and the table; always on | 10 N |

The reward (`task.reward`) is a sum of independent terms in four groups. A weight of 0 turns a term off; it is then not computed at all.

| Term | Rewards |
| --- | --- |
| `object_tracking.position` | Objects at the place of the demonstration: points on the object, orientation and joints |
| `object_tracking.velocity` | Objects that move as fast as in the demonstration |
| `hand_tracking.position.exp` | Wrists and fingers close to the reference |
| `hand_tracking.position.quadratic` (off) | The same, but almost without a penalty for small errors |
| `hand_tracking.velocity` | Hands that move only when the reference moves, which suppresses trembling |
| `regularization.joint_target_acceleration.absolute` | Smooth commands |
| `regularization.joint_target_acceleration.relative` (off) | Smooth corrections; roughness of the reference commands is not penalized |
| `contact` (off) | See [contact rewards](#contact-rewards) |

If the hand moves too much, raise `hand_tracking.velocity`. If it cannot leave the reference where it has to, lower `hand_tracking.position`. A joint that has to leave the reference loses only its own share of the reward, since every wrist and finger joint is scored separately.

### Contact rewards

These compare the contacts of the robot with those of the human. `contact.event` and `contact.distance` need [human contact](inputs.md#human-contact) from postprocessing; `contact.flashchord` finds the human contacts itself.

| Term | Rewards |
| --- | --- |
| `contact.event`, `contact.distance` | Touching the object when the human does, or being close to those points. Uses the [contact mapping](robots.md#contact-mapping) |
| `contact.flashchord` | The three contact rewards of FlashCHORD: similar possible forces, no missing contacts, no unintended contacts. Sharpa hand and MJWarp only |

## Where episodes start

Training would take long if every episode began at the first frame. Therefore 10% of the episodes (`reset.full_sequence_probability`) run from beginning to end, and the others start somewhere in the demonstration and usually last 5 seconds. `reset.frame_sampling.recipe` decides where:

| Method | Starts more often |
| --- | --- |
| `supermimic_sampling` (default) | In parts with a low return, mixed with 50% uniform starts |
| `uniform_sampling` | Everywhere equally |
| `success_guided_sampling` | Where episodes often fail |

Each method has its own section with settings under `reset.frame_sampling`. Durations are in seconds. Setting `episode_duration_s` or `success_horizon_s` to `null` lets episodes run to the end of the demonstration.

By default an episode starts exactly in the reference state. Under `reset.state_initialization` you can add noise (`reference_noise`) or hold the objects for a moment so that the hand can take hold (`stabilization`).

`task.source_window.start_s` and `end_s` restrict the training to a part of the demonstration. Do not use them for a controller that will be evaluated.

## Ignored rotation errors and initial velocity

Some demonstrations ask for something that nobody measured or that physics does not allow:

- **`task.reference.ignore_object_axis_rotation_error`**: Ignores the rotation errors of the objects about their own axis. A pen looks the same from all sides, so its recorded rotation about this axis is arbitrary. With `enabled=true` and the `axis` in the object frame, for example `[0,1,0]`, this rotation counts nowhere in the training: not in the observations, rewards and limits, and not in the validation. The simulated object still rolls as it wants. Do not use it if this rotation is the task: a screwdriver is symmetric too, but turning it is the point. One axis applies to all objects, and it should pass through the origin of the object frame, because position errors are not corrected. h2r-bench counts all rotations, so its scores can be lower than those of the validation.
- **`initial_velocity=demo`** (without `rl_train`, because action retargeting uses it too): The robot and the objects start with the velocity of the demonstration instead of at rest (`static`, the default). Use it if the demonstration begins in the middle of a fast motion. h2r-bench always starts at rest, so `leanretarget eval` refuses such a controller.

## Observations

The policy (actor) sees what is available on the robot; the critic, used only in training, can see more. The settings are under `task.observation`:

- `shared_terms`: seen by both.
- `actor_terms`: added for the policy only.
- `critic_privileged_terms`: exact simulation values for the critic only.

To train a policy that does not observe the objects, move `object_state_history` from `shared_terms` to `critic_privileged_terms`.

## Domain randomization

Randomizing the simulation makes the policy robust to errors of the model. There are two presets:

| Preset | For | Randomizes |
| --- | --- | --- |
| `narrow` (default) | Good scores with short training. Covers the differences between the training and the evaluation simulators | Physics by ±10%, small sensor noise, a small continuous disturbance of the objects (twice that of the evaluation) |
| `wide` | Policies for a real robot. Not yet tested in sim-to-real transfer | Larger physics changes and noise, sensor offsets, delays, and occasional strong pushes instead of the small continuous disturbance |

```bash
stage/rl_train/domain_randomization=wide
```

You can still change single values after choosing a preset. The [preset files](../conf/stage/rl_train/domain_randomization/) list all of them.

In `wide`, the range depends on how well a quantity can be known:

| Quantity | Range |
| --- | --- |
| Measurable: object mass; delay of observations and actions | ×0.8–1.2; 0–2 and 0–1 steps |
| Hard to measure: sliding friction; other friction; inertia; center of mass | ×0.5–1.5; ×0.5–2; ×0.7–1.3; up to 2 cm |
| Robot, can be calibrated: controller gains; armature; finger zero position | ×0.9–1.1; ×0.8–1.2; ±0.01 rad |
| Robot, changes with wear and temperature: joint friction and damping | ×0.5–2 |
| Perception, noise in every step: fingers; objects | ±0.02 rad; ±2 mm and ±0.02 rad |
| Perception, constant offset per episode: objects; object hinges | ±5 mm and ±0.05 rad; ±0.02 rad |

Good to know:

- Physical properties are drawn once per environment, offsets and observation delays per episode, noise and action delays per step.
- Friction is drawn for each pair of materials (hand–object, object–table), so the simulator uses exactly the drawn value.
- Strong pushes happen only while an object is in the air. Set `domain_randomization.object_push.only_when_lifted=false` to change this.
- Playback and evaluation use none of this. The validation during training uses only the small continuous disturbance of the evaluation.
- To add a new kind of randomization, put its structure in `common.yaml` and its values in both presets.

## Virtual object control (VOC)

`curriculum.voc.enabled=true` lets an invisible force carry the objects along the demonstration at the start of the training and withdraws it step by step, as in FlashCHORD. This can help when the policy does not learn to hold an object at all. FlashSAC only.

- `schedule` lists the strength over the course of the training, as fractions of `max_iterations`. By default it is full for the first 8% and zero from 50% on. Keep `max_iterations` when you resume a training.
- `reset_hold.enabled=true` also holds the objects in place at the start of each episode, and `reset_hold.finger_opening.enabled=true` starts with slightly opened fingers. `stabilization` must then be off.
- While the force is active, the training metrics are too optimistic (`Curriculum/voc_scale` shows its strength). Compare runs only after it has reached zero, or in h2r-bench.

## Smoother commands

If the commands are still too rough with the smoothness reward, a low-pass filter can be applied to them, separately for `arm` and `fingers`:

```text
rl_train.task.control.target_lpf.fingers.enabled=true
rl_train.task.control.target_lpf.fingers.cutoff_hz=5
```

The defaults are 10 Hz for the arm and 5 Hz for the fingers. A lower cutoff is smoother but delays the motion more. The trained controller applies the same filter in the evaluation.

## FlashSAC settings

These are under `training`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `actor_ema` | 0.9995 | The delivered policy is a moving average of the trained one, which makes it more stable. 0 turns this off |
| `algo_params.actor_std_mode` | `state_independent` | `state_dependent` lets the amount of exploration depend on the state |
| `replay_sampling` | `null` | `uniform_timestep` trains equally on all parts of the demonstration; `uniform_transition` samples uniformly and records statistics. Both need `n_step=1` and `decay_step=0` |
| `runtime.replay_storage_dtype` | `float16` | `float32` stores the collected data more precisely and needs more memory |

## Combinations that do not work

| Option | Does not work with |
| --- | --- |
| `task.reward.contact.flashchord` | MuJoCo as the training simulator |
| Checkpoints made before a change of the task format | The current code. Use the commit they were trained with |
