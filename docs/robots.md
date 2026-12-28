# Robots

The task brings the robot model. LeanRetarget adds its own settings for each robot in [conf/robot/](../conf/robot/): tracking points, wrist calibration, neutral pose and joint scales. The file name is the name of the robot in h2r-bench; select it with `robot=<name>`, or `--robot <name>` in the pipeline.

| Robot | Description | Supported by |
| --- | --- | --- |
| `vw_free_sharpa_wave` (default) | Two Sharpa Wave hands; each wrist floats freely and follows a pose target | All default methods. The robot of suite v0.4 |
| `vw_free_wuji_hand2_2` | Two Wuji Hand 2.2 on free wrists | All default methods |

If a task uses only one hand, the other hand of the robot waits at its `parking_pose`.

`sim_hz` is the physics rate for action retargeting and training: 120 Hz for Sharpa and 240 Hz for Wuji. It must be a multiple of the control rate (30 Hz). After changing it, regenerate the actions. The evaluation always runs at 300 Hz.

## Joint scales

A radian at a finger and a meter at the wrist cannot be compared directly, so costs and rewards divide the motion of every joint by a scale. The values in `robot.joint_scales` are relative, with `fingers: 1.0` as the base; the weight of each cost sets the overall strength.

| Key | Affects |
| --- | --- |
| `kinematic_retarget.sequential_velocity` | Smoothness in the frame-by-frame pass of Lean IK |
| `kinematic_retarget.full_traj_velocity`, `full_traj_acceleration` (optional) | Smoothness in the whole-trajectory pass of Lean IK |
| `kinematic_retarget.full_traj_step` | Largest step per iteration in that pass, in m or rad |
| `action_retarget_position`, `action_retarget_velocity` | How closely iLQR tracks the reference |
| `action_retarget_acceleration` | Smoothness of the iLQR commands |
| `rl_target_acceleration` | The smoothness reward in training |
| `rl_action_residual` | How far the policy can move a joint away from the reference command |

Each entry has a value for `fingers`, a value for `arm` and optional `joint_overrides` by joint name. The arm value is `{translation, rotation}`: sliding joints use the first, hinges the second and free wrists both. An arm with hinges only gives just `rotation`.

A larger scale means that more motion is tolerated. For example, `robot.joint_scales.rl_target_acceleration.fingers=0.4` changes only the smoothness reward of the fingers.

The frame-by-frame pass looks only at the previous frame, so strong smoothing there makes the hand lag behind. For `vw_free` robots, extra wrist smoothing is therefore applied only in the whole-trajectory pass.

## Viewing a robot

```bash
uv run --no-sync leanretarget view --robot vw_free_sharpa_wave --task /path/to/task \
  visualization.mode=contact \
  hydra.run.dir="$(mktemp -d /tmp/leanretarget-contact-mapping-XXXXXX)"
```

The task must have been prepared for that robot. With `LEANRETARGET_MANO_ASSETS_ROOT` set, it also shows the human hand. `Mapping mode` in the page switches between the tracked keypoints (`Keypoint Mapping`) and the contact regions (`Contact Mapping`).

## Contact mapping

Contact rewards need to know which robot links stand for which part of the human hand. This is `robot.contact_mapping`, defined for example in the [default robot](../conf/robot/vw_free_sharpa_wave.yaml). To edit it in the viewer:

1. Select `Contact Mapping` and set `Interaction` to `Edit`.
2. Click a human segment, then a robot link.
3. Use `Add to human link` or `Remove from human link`. A segment can have any number of links, and a link can belong to several segments.
4. Check the preview and the target file, then press `Validate and save`. Only `contact_mapping` in that file changes.

To save to another file of the same robot, set `visualization.contact_mapping_config_path`, and use that file for the training. After a change, only the training has to run again, not the IK or the action retargeting. The training also needs [human contact](inputs.md#human-contact) from postprocessing.
