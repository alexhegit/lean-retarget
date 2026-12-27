"""Compare every physical field of two compiled scenes, ignoring free-root placement."""


def validate_nominal_setup(source, target):
    """Compare the existing scene recipe's physical fields, excluding initial state."""
    import mujoco
    import numpy as np

    def same(label, first, second):
        if (
            np.shape(first) != np.shape(second)
            or not np.allclose(first, second, atol=1e-10, rtol=0)
        ):
            raise ValueError(f"action / physics nominal setup mismatch: {label}")

    for name in (
        "gravity", "integrator", "solver", "iterations", "ls_iterations", "cone", "impratio",
    ):
        same(name, getattr(source.opt, name), getattr(target.opt, name))
    for name in (
        "actuator_trntype", "actuator_gaintype", "actuator_biastype", "actuator_dyntype",
        "actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_gear",
        "actuator_ctrlrange", "actuator_forcerange",
        "actuator_ctrllimited", "actuator_forcelimited",
        "geom_type", "geom_size", "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
        "geom_condim", "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap",
        "jnt_type", "jnt_axis", "jnt_pos", "jnt_range", "jnt_limited", "jnt_stiffness",
        "jnt_actfrcrange", "jnt_actfrclimited", "jnt_actgravcomp",
        "dof_damping", "dof_frictionloss", "dof_armature", "dof_solref", "dof_solimp",
    ):
        same(name, getattr(source, name), getattr(target, name))
    # Free-root entries in qpos_spring encode placement, not a joint rest angle.
    spring_qpos = source.jnt_qposadr[np.isin(
        source.jnt_type, [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE]
    )]
    same("qpos_spring", source.qpos_spring[spring_qpos], target.qpos_spring[spring_qpos])
    free_bodies = set(source.jnt_bodyid[source.jnt_type == mujoco.mjtJoint.mjJNT_FREE])
    for i in range(1, source.nbody):
        name = source.body(i).name
        other = target.body(name).id
        fields = ["body_mass", "body_inertia", "body_ipos", "body_iquat"]
        if i not in free_bodies:
            fields += ["body_pos", "body_quat"]
        for field in fields:
            same(f"{name}.{field}", getattr(source, field)[i], getattr(target, field)[other])
