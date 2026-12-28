# Tasks and inputs

LeanRetarget starts from a **task directory** made by [h2r-bench](https://github.com/DexRetargetBench/h2r-bench). It contains `task.json`, which refers to a demonstration (the motion of the human hands and the objects), a robot package and the physics scene.

The repository includes two [example tasks](../examples/README.md). To use another demonstration, package it with `prepare-task` in [h2r-bench](evaluation.md#installing-the-benchmark), or build many with `prepare-suite`. For example, with the demonstration that h2r-bench ships:

```bash
cd ../h2r-bench
ROBOT=$("$BENCH" prepare-robot suite_version=v0.4)
"$BENCH" prepare-task --demo examples/demos/taco/seq_20230930_121 --robot "$ROBOT" --output /path/to/new-task
```

h2r-bench also decides everything that the evaluation shares between methods: the trajectory, the masses and hinges of the objects, the collision shapes, the environment and the contact parameters. To change one of these, build a new task there.

The import reads the formats `h2r-task-v2` and `h2r-task-v1`. Keep the task directory unchanged and readable: later stages and the evaluation go back to it.

## What is imported

- **Units and time**: meters, radians, `wxyz` quaternions, a fixed world frame, and 30 frames per second starting at zero.
- **Hands**: only the hands listed in `hand_sides` of the task. All later stages process just these.
- **Objects**: any number of rigid objects, and articulated objects with passive hinges. The robot has to track all of their parts, even if the benchmark scores only some (`demo.scoring_parts`).
- **Environment**: the table, box supports and fixed meshes. They can be touched in simulation but are not tracked.
- **Collision shapes**: used as provided. Capsules stay exact capsules; only the viewer turns them into meshes.

Objects whose root is fixed to the world are supported in principle, but no current suite contains one and this has not been tested in training.

### Fingertips

There are several ways to define where a human fingertip is. The default, `import.fingertip_keypoints=surface`, uses points on the skin that correspond to the tracking points of the Sharpa Wave hand: the middle of the rounded fingertip, facing halfway between the finger pad and the tip. For a robot that needs the original MANO fingertips, use `native`; add `import.fingertip_keypoints=native`. After a change, run the import and all later stages again.

<details>
<summary>The MANO vertices used, from thumb to little finger</summary>

Right hand `766, 327, 442, 576, 691`; left hand `766, 332, 442, 578, 694`. The other 16 keypoints are unchanged.

</details>

## Features added by postprocessing

Postprocessing adds features for the methods and changes neither the scene nor the trajectory. It is required even for methods that do not use the features. The settings are in [postprocess.yaml](../conf/stage/postprocess.yaml).

| Feature | Default | Used by |
| --- | --- | --- |
| Tracking points on every object part | on | Object tracking in training |
| Human contact | off | Contact rewards, see below |

### Human contact

With `postprocess.contacts.enabled=true`, postprocessing records for every frame which parts of the hand (15 finger segments and the palm) are close to which object part. This is purely geometric and does not measure forces. It needs [chumpy](install.md#optional-components) and the licensed models from [MANO](https://mano.is.tue.mpg.de/), whose location you give in `LEANRETARGET_MANO_ASSETS_ROOT`. The models must be the ones that the demonstration was made with; this is checked by hash.

To choose which robot links correspond to which human segments, see [contact mapping](robots.md#contact-mapping).

## Changing the training physics

`stage/rl_train/simulator=mujoco` or `mjwarp` selects the simulator for training. By default the scene uses the physics of the task. For experiments you can override single values with `scene_physics`, for example:

```text
+scene_physics.robot.hand_joints.damping=0.0
+scene_physics.robot.actuator_ctrl_limited=true
```

`object_joint_couplings` makes object joints follow others, for mechanisms that a tree of hinges cannot describe. For example, some cubies of a Rubik's cube turn with two layers; their own hinge has to follow the layer that they do not hang on:

```text
+scene_physics.object_joint_couplings={turn_uf:turn_f}
```

h2r-bench does not know these couplings, so a controller trained with them cannot be evaluated there.

Use the same values for action retargeting and training, and regenerate the actions after a change. The evaluation always uses its own scene, so these settings never affect the scores directly.
