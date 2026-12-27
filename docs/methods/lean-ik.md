# Lean IK

Lean IK is the default kinematic retargeting method. It finds joint trajectories with which the robot hands imitate the human hands, while keeping joint limits and avoiding penetration. It runs on the GPU and needs no extra packages.

```bash
uv run --no-sync leanretarget kinematic --input /path/to/postprocessed-demo
```

## Viewing the result

```bash
uv run --no-sync leanretarget view /path/to/kinematic-reference hydra.run.dir=/tmp/kinematic-view
```

Check that the hands hold the objects as in the demonstration. A good result is a good starting point for training, but it does not take physics into account.

## Common settings

They are under `kinematic.method`; all are explained in [lean_ik.yaml](../../conf/stage/kinematic/lean_ik.yaml).

| Setting | Default | Meaning |
| --- | --- | --- |
| `objective.geometry.node_weighting.manual_weights.<keypoint>` | tips 1, wrist 0.1, others 0 | How important each keypoint is. Both hands share the values, and only their ratio matters |
| `objective.geometry.term_weighting.<finger>.c` | 0 | Above 0, the finger also keeps its distance to the object surface. All object meshes must then be closed |
| `objective.temporal_smoothing.velocity` | 3.4722e-5 | Smoothness. The [joint scales](../robots.md#joint-scales) distribute it over the joints |
| `penetration_tolerance_m` | 0.002 | Allowed penetration |
| `target_fps` | 120 | Frames per second of the result. The motion keeps its speed |
| `joint_optimization.enabled` | true | Optimizes the whole trajectory after the frame-by-frame pass |
| `native_penetration_check` | false | Checks the result again with MuJoCo and solves again with a tighter tolerance if needed |

To solve only a part of the demonstration while you try out settings, use `kinematic.start` and `kinematic.end` (frames).

## Robots

**Free wrists** (`vw_free_*`, the default). The wrist is solved directly as a position and orientation. In the result, it takes seven columns: x, y, z, qw, qx, qy, qz. The settings for a base, a torso and the posture have no effect.

**One hand.** If the task uses one hand, only that hand is solved. The other waits at the `parking_pose` of the robot configuration, where it must not touch anything.

## How it works

1. **First frame.** The hand is fitted without the objects, then again with all collisions.
2. **Frame by frame.** Each frame starts from the solution of the previous one. This gives a valid trajectory, but one that lags slightly behind the human.
3. **Whole trajectory.** All frames are optimized together, which removes the lag. A step is kept only if the total cost decreases and no frame penetrates more than allowed. This stops when the last three steps bring little improvement (`cost_tolerance`).

If a frame has no solution, the solver first allows a small violation and reduces it. If that fails, it moves the objects from the previous frame to this one in small steps. Such frames are listed under `gpu_recovery_events` in the result.

Collision shapes come from the scene of the task; meshes are treated as convex.

<details>
<summary>The cost function</summary>

For a robot point `r`, the human point `h` and the signed distance `d` to the object (positive outside), there are three errors. `A` averages over the neighboring keypoints of the same hand:

```text
x = max(d(h), 0)
e_abs     = r - h
e_hand    = (I-A)(r-h)
e_surface = d(r) - x
```

- `e_hand` keeps the shape of the hand. It ignores where the hand is, but not how large it is.
- `e_abs` keeps the position.
- `e_surface` keeps the distance to the object.

Each keypoint `i` of the K hands gets a share `w_i` of a fixed budget, which is divided among the three errors by `a`, `b` and `c` of its finger. `R_i` is `x_thres_m`; the surface term counts only for keypoints that are closer than this in the demonstration:

```text
g_i = floor + (1-floor)*exp(-decay*x_i)       # mode=distance_weighting
g_i = manual_weights[keypoint_name_i]       # mode=manual; not multiplied by the distance weight
g_i = 1                                    # enabled=false, overrides both modes
w_i = K*g_i/sum(g)
p_i = (exp(-(x_i/sigma_i)^2)-exp(-(R_i/sigma_i)^2))
      / (1-exp(-(R_i/sigma_i)^2))            # x_i<R_i; 0 otherwise
(pi_hand, pi_abs, pi_surface)_i = (a_i,b_i,c_i*p_i)/(a_i+b_i+c_i*p_i)
E_geometry = geometry * sum_i w_i * (
    pi_hand_i*||e_hand_i||² + pi_abs_i*||e_abs_i||² + pi_surface_i*e_surface_i²)
E_total = E_geometry + E_temporal + E_posture + E_joint_limit
```

`a + b` must be greater than 0. The result reports the total as `solver_cost`, the three geometry terms as `geometry_cost_terms`, and the smallest distance of each frame as `minimum_signed_distance_m`.

</details>
