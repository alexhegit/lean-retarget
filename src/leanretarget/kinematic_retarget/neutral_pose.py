"""Resolve the robot's authored non-base pose in MuJoCo joint coordinates."""

import numpy as np


def joint_position_limits(model, names, components):
    limits = np.array([model.joint(name).range for name in names])
    for component in components.values():
        for name, bounds in component.joint_limit_overrides.items():
            row = limits[names.index(name)]
            if bounds.get("lower") is not None:
                row[0] = max(row[0], bounds["lower"])
            if bounds.get("upper") is not None:
                row[1] = min(row[1], bounds["upper"])
    return limits.T


def neutral_joint_positions(model, names, base_names, pose, low, high):
    expected = set(names).difference(base_names)
    if set(pose) != expected:
        raise ValueError(
            f"robot.neutral_pose must cover every non-base joint: "
            f"missing={sorted(expected - set(pose))}, unexpected={sorted(set(pose) - expected)}"
        )
    q = model.qpos0[[model.joint(name).qposadr.item() for name in names]].copy()
    for i, name in enumerate(names):
        if name in pose:
            if not low[i] <= pose[name] <= high[i]:
                raise ValueError(f"robot.neutral_pose.{name} outside [{low[i]}, {high[i]}]")
            q[i] = pose[name]
    return q
