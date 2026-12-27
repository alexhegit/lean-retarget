"""Product arrays: the target states used by action planning, separate from its rollout."""

import numpy as np


def reference_arrays(bundle, state_count):
    """Copy the solved prefix of an already sampled reference bundle."""
    if not 2 <= state_count <= bundle.frame_count:
        raise ValueError("saved reference must cover the solved state prefix")
    from leanretarget.contracts.reference import joint_columns

    # q and dq follow the q/v layout of the joints (seven/six columns per pose joint).
    columns = {}
    for c in bundle.robot_components.values():
        for name, unit, qc, vc in zip(c.joint_names, c.joint_units, *joint_columns(c.joint_units)):
            columns[name] = (c.q[:, qc], c.dq[:, vc], unit)
    joints = bundle.mjcf_joint_order
    arrays = {
        "reference_source_timestamps": bundle.query_times[:state_count].copy(),
        "reference_time_scaling_mode": np.asarray("none"),  # Part of the artifact schema.
        "reference_robot_joint_names": np.asarray(joints),
        "reference_robot_joint_units": np.asarray([columns[n][2] for n in joints]),
        "reference_robot_q": np.column_stack([columns[n][0][:state_count] for n in joints]),
        "reference_robot_dq": np.column_stack([columns[n][1][:state_count] for n in joints]),
    }
    multiple = len(bundle.objects) > 1
    if multiple:
        arrays["reference_object_instance_ids"] = np.asarray(list(bundle.objects))
    for index, (instance_id, entry) in enumerate(bundle.objects.items()):
        obj = entry.target
        prefix = f"reference_object_{index}_" if multiple else "reference_object_"
        arrays.update(
            {
                prefix + "instance_id": np.asarray(instance_id),
                prefix + "asset_id": np.asarray(obj.asset_id),
                prefix + "joint_names": np.asarray(obj.joint_names, dtype=str),
                prefix + "joint_units": np.asarray(
                    ["rad" if j.joint_type == "revolute" else "m" for j in entry.asset.joints],
                    dtype=str,
                ),
            }
        )
        for field in ("root_pose", "root_twist", "q", "dq"):
            arrays[prefix + field] = getattr(obj, field)[:state_count].copy()
    return arrays
