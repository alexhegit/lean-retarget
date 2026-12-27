"""Load a materialized scene through UniLab and check a few physics steps before training."""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

from leanretarget.fields import (
    file_sha256,
    mapping,
    read_json,
    write_json,
)
from leanretarget.physics_retarget.tracking.scene import (
    TrackingSceneJob,
    compose_pose,
)
from leanretarget.scene.mjwarp import constraint_capacity
from leanretarget.scene.mujoco_scene import (
    check_object_physics,
)


def run_scene_smoke_in_process(
    *,
    job: TrackingSceneJob,
    num_envs: int = 1,
    sim_dt: float = 1.0 / 120.0,
    num_steps: int = 1,
    sim_backend: str = "mujoco",
    device: str = "cpu",
    mjwarp_njmax: int | None = None,
) -> dict[str, object]:
    """Run the scene lifecycle check through the benchmark interpreter."""
    payload = run_scene_smoke(
        request_path=job.request_path,
        num_envs=num_envs,
        sim_dt=sim_dt,
        num_steps=num_steps,
        sim_backend=sim_backend,
        device=device,
        mjwarp_njmax=mjwarp_njmax,
    )
    manifest = read_json(job.manifest_path)
    manifest["runtime"] = payload.get("runtime")
    manifest["smoke"] = {key: value for key, value in payload.items() if key != "runtime"}
    transition = manifest.get("representation_transition")
    if isinstance(transition, dict) and payload.get("status") == "passed":
        transition["status"] = "passed_selected_frame_kinematic_check"
        transition["observed_selected_frame_checks"] = payload.get("representation_transition")
    write_json(job.manifest_path, manifest)
    return payload


def run_scene_smoke(
    *,
    request_path: str | Path,
    num_envs: int,
    sim_dt: float,
    num_steps: int,
    sim_backend: str = "mujoco",
    device: str = "cpu",
    mjwarp_njmax: int | None = None,
) -> dict[str, object]:
    """Run the scene lifecycle check through the in-process UniLab backend.

    Args:
        request_path: Materialized scene request describing expected identities.
        num_envs: Number of environments in the selected simulator.
        sim_dt: Physics step duration in seconds.
        num_steps: Number of bounded physics steps.

    Returns:
        JSON-compatible scene inventory and lifecycle evidence.
    """
    import mujoco
    import numpy as np
    from unilab.base.backend_factory import create_backend
    from unilab.base.scene import SceneCfg

    from leanretarget.physics_retarget.tracking.backend.device import configure_process_device
    from leanretarget.scene.mujoco_xml import preserve_unisim_mesh_hull_limits

    request = read_json(Path(request_path).expanduser().resolve())
    if request.get("schema_version") != ("leanretarget.rl_tracking_scene_worker_request.v1"):
        raise ValueError("unsupported TRACKING scene worker request schema")
    scene_xml = Path(str(request["scene_xml"])).expanduser().resolve()
    if not scene_xml.is_file():
        raise FileNotFoundError(f"materialized scene XML does not exist: {scene_xml}")
    manifest_path = Path(str(request["manifest"])).expanduser().resolve()
    verified_file_count = _verify_scene_file_hashes(scene_xml, manifest_path)
    # MJCF compilation validates authored geometry and named parameters offline.
    # Runtime reset/step below always uses the selected simulator.
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    configure_process_device(sim_backend, device)
    preserve_unisim_mesh_hull_limits()
    backend = create_backend(
        sim_backend,
        SceneCfg(model_file=str(scene_xml)),
        num_envs=num_envs,
        sim_dt=sim_dt,
        **constraint_capacity(sim_backend, mjwarp_njmax),
    )
    import torch

    # Both backends accept state tensors on the caller's device.
    tensor_device = device

    def reset_rows(ids, qpos, qvel):
        backend.set_state_tensor(
            torch.as_tensor(ids, dtype=torch.int64, device=tensor_device),
            torch.as_tensor(qpos, dtype=torch.float32, device=tensor_device).contiguous(),
            torch.as_tensor(qvel, dtype=torch.float32, device=tensor_device).contiguous(),
        )

    def state_values(fields):
        return {
            name: value.cpu().numpy().copy()
            for name, value in backend.get_state_views(fields).items()
        }

    backend.materialize()
    actuator_joint_names = tuple(backend.get_actuator_joint_names())
    expected_actuators = tuple(request["expected_actuator_joint_names"])
    if actuator_joint_names != expected_actuators:
        raise ValueError("scene actuator order does not match the bimanual reference mapping")

    keyframe_name = str(request["initial_keyframe"])
    keyframe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name)
    if keyframe_id < 0:
        raise ValueError(f"scene lacks initial keyframe {keyframe_name!r}")
    initial_qpos = np.asarray(model.key_qpos[keyframe_id], dtype=np.float64).copy()
    initial_qvel = np.zeros((num_envs, int(model.nv)), dtype=np.float64)
    initial_qpos_batch = np.broadcast_to(initial_qpos, (num_envs, initial_qpos.size)).copy()
    # Keep authored qpos0 untouched: MuJoCo uses it when deriving model constants.
    # Episode reset installs the named keyframe explicitly through UniLab state APIs.
    reset_rows(np.arange(num_envs, dtype=np.int32), initial_qpos_batch, initial_qvel)
    state = state_values(("qpos", "qvel"))
    reset_qpos, reset_qvel = state["qpos"], state["qvel"]
    if reset_qpos.shape != initial_qpos_batch.shape or reset_qvel.shape != initial_qvel.shape:
        raise NotImplementedError(
            "UniSim state views must match the generalized layout accepted by set_state_tensor"
        )
    initial_error = float(np.max(np.abs(reset_qpos - initial_qpos[None, :])))
    state_tolerance = 1.0e-6
    if initial_error > state_tolerance:
        raise ValueError(
            f"UniSim set_state_tensor did not install the reference state: {initial_error}"
        )

    named_errors: dict[str, float] = {}
    expected_robot_q = mapping(request.get("expected_robot_joint_q"), "expected robot joint q")
    for joint_name, expected in expected_robot_q.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(joint_name))
        if joint_id < 0:
            raise ValueError(f"scene lacks robot joint {joint_name!r}")
        address = int(model.jnt_qposadr[joint_id])
        expected = np.atleast_1d(np.asarray(expected, dtype=np.float64))
        named_errors[str(joint_name)] = float(
            np.max(np.abs(reset_qpos[0, address:address + expected.size] - expected))
        )
    root_addresses = []
    hinge_addresses: dict[str, int] = {}
    for instance_id, bindings in request["objects"].items():
        initial = request["initial_objects"][instance_id]
        root_joint_name = bindings["root_joint"]
        root_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, root_joint_name)
        if root_joint_id < 0:
            raise ValueError("scene lacks the bound object root joint")
        if int(model.jnt_type[root_joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("object root must be a free joint")
        physical_parameters = mapping(
            request.get("expected_physical_parameters"), "expected physical parameters"
        )
        physical_parameters = {**physical_parameters, **physical_parameters["objects"][instance_id]}
        expected_object_q = mapping(
            dict(zip(initial["joint_names"], initial["q"], strict=True)), "expected object joint q"
        )
        for name in bindings["joint_names"]:
            hinge_joint_name = bindings["joints"][name]
            hinge_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge_joint_name)
            if hinge_joint_id < 0:
                raise ValueError(f"scene lacks the bound object joint {hinge_joint_name!r}")
            if int(model.jnt_type[hinge_joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError("object joint must be a hinge joint")
            hinge_parameters = mapping(
                physical_parameters["joints"][name], "expected joint parameters"
            )
            hinge_dof_address = int(model.jnt_dofadr[hinge_joint_id])
            if (
                bool(model.jnt_limited[hinge_joint_id]) != (hinge_parameters["limits"] is not None)
                or not np.allclose(
                    model.jnt_axis[hinge_joint_id], hinge_parameters["axis"], atol=1.0e-12
                )
                or (
                    hinge_parameters["limits"] is not None
                    and not np.allclose(
                        model.jnt_range[hinge_joint_id], hinge_parameters["limits"], atol=1.0e-12
                    )
                )
                or not np.isclose(model.dof_damping[hinge_dof_address], hinge_parameters["damping"])
                or not np.isclose(
                    model.dof_frictionloss[hinge_dof_address], hinge_parameters["frictionloss"]
                )
                or not np.isclose(
                    model.dof_armature[hinge_dof_address], hinge_parameters["armature"]
                )
                or (
                    hinge_parameters.get("solimpfriction") is not None
                    and not np.allclose(
                        model.dof_solimp[hinge_dof_address],
                        hinge_parameters["solimpfriction"],
                        atol=1.0e-12,
                        rtol=0,
                    )
                )
            ):
                raise ValueError(
                    "compiled object joint parameters differ from the physical profile"
                )
            address = int(model.jnt_qposadr[hinge_joint_id])
            hinge_addresses[hinge_joint_name] = address
            named_errors[hinge_joint_name] = abs(
                float(reset_qpos[0, address]) - float(expected_object_q[name])
            )
        parts = mapping(physical_parameters.get("parts"), "expected physical parts")
        check_object_physics(model, bindings, parts, backend=backend)
        root_address = int(model.jnt_qposadr[root_joint_id])
        root_addresses.append(root_address)
        expected_root = np.asarray(initial["root_pose"], dtype=np.float64)
        named_errors[root_joint_name] = float(
            np.max(np.abs(reset_qpos[0, root_address : root_address + 7] - expected_root))
        )
    if max(named_errors.values()) > state_tolerance:
        raise ValueError("named reference state differs from the compiled keyframe")

    reference_data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, reference_data, keyframe_id)
    mujoco.mj_forward(model, reference_data)
    wrist_evidence: dict[str, dict[str, float]] = {}
    expected_wrist_checks = mapping(request.get("expected_wrist_checks"), "expected wrist checks")
    for component_name, raw_check in expected_wrist_checks.items():
        check = mapping(raw_check, f"expected wrist check {component_name}")
        tracking_pose = mapping(check.get("tracking_pose"), f"tracking pose {component_name}")
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(check["tracking_body"]))
        if body_id < 0:
            raise ValueError(f"scene lacks wrist tracking body for {component_name}")
        observed = compose_pose(
            (*reference_data.xpos[body_id], *reference_data.xquat[body_id]),
            (*tracking_pose["xyz"], *tracking_pose["wxyz"]),
        )
        observed_position = observed[:3]
        observed_quaternion = observed[3:] / np.linalg.norm(observed[3:])
        target = np.asarray(check["target_pose_xyz_wxyz"], dtype=np.float64)
        position_residual = float(np.linalg.norm(observed_position - target[:3]))
        orientation_residual = float(
            2.0 * np.arccos(np.clip(abs(float(np.dot(observed_quaternion, target[3:]))), 0.0, 1.0))
        )
        expected_position = float(check["expected_position_residual_m"])
        expected_orientation = float(check["expected_orientation_residual_rad"])
        if (
            abs(position_residual - expected_position) > state_tolerance
            or abs(orientation_residual - expected_orientation) > state_tolerance
        ):
            raise ValueError(
                f"MJCF wrist residual differs from reference evidence for {component_name}"
            )
        wrist_evidence[str(component_name)] = {
            "position_residual_m": position_residual,
            "orientation_residual_rad": orientation_residual,
        }

    frame_names = tuple(request["expected_frame_body_names"])
    body_ids = backend.get_body_ids(frame_names)
    collision_masks = mapping(request.get("expected_collision_masks"), "expected collision masks")
    expected_object_mask = mapping(collision_masks.get("object"), "expected object collision mask")
    for geom_name in request["expected_object_collision_geoms"]:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(geom_name))
        if geom_id < 0:
            raise ValueError(f"scene lacks object collision geom {geom_name!r}")
        if int(model.geom_contype[geom_id]) != int(expected_object_mask["contype"]) or int(
            model.geom_conaffinity[geom_id]
        ) != int(expected_object_mask["conaffinity"]):
            raise ValueError(f"object collision mask drifted for {geom_name!r}")
    table_mask = collision_masks.get("table")
    if table_mask is not None:
        expected_table_mask = mapping(table_mask, "expected table collision mask")
        table_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_surface")
        if table_geom_id < 0:
            raise ValueError("enabled table lacks table_surface geom")
        if int(model.geom_contype[table_geom_id]) != int(expected_table_mask["contype"]) or int(
            model.geom_conaffinity[table_geom_id]
        ) != int(expected_table_mask["conaffinity"]):
            raise ValueError("table collision mask drifted")
        expected_table_surface_z = float(request["expected_table_surface_z_m"])
        if (
            abs(
                float(reference_data.geom_xpos[table_geom_id, 2])
                + float(model.geom_size[table_geom_id, 2])
                - expected_table_surface_z
            )
            > 1.0e-12
        ):
            raise ValueError("compiled table surface height differs from the resolved height")

    perturbed_qpos = reset_qpos.copy()
    perturbed_qpos[0, [*root_addresses, *hinge_addresses.values()]] += 0.01
    reset_rows(np.asarray([0], dtype=np.int32), perturbed_qpos[:1], reset_qvel[:1])
    perturbed_error = float(np.max(np.abs(state_values(("qpos",))["qpos"][0] - initial_qpos)))
    reset_rows(np.asarray([0], dtype=np.int32), initial_qpos[None, :], initial_qvel[:1])
    qpos = state_values(("qpos",))["qpos"]
    selected_reset_error = float(np.max(np.abs(qpos[0] - initial_qpos)))
    actuator_qpos_indices = backend.get_joint_state_qpos_indices(actuator_joint_names)
    controls = qpos[:, actuator_qpos_indices].copy()
    backend.step_tensor(
        torch.as_tensor(controls, dtype=torch.float32, device=tensor_device).contiguous(),
        nsteps=num_steps,
    )
    state = state_values(("qpos", "qvel"))
    stepped_qpos, stepped_qvel = state["qpos"], state["qvel"]
    if not np.isfinite(stepped_qpos).all() or not np.isfinite(stepped_qvel).all():
        raise ValueError("TRACKING scene produced non-finite state after stepping")
    if selected_reset_error > state_tolerance:
        raise ValueError("selected UniLab state reset did not restore the initial keyframe")

    result: dict[str, object] = {
        "schema_version": "leanretarget.rl_tracking_scene_smoke.v1",
        "status": "passed",
        "runtime": _runtime_versions(),
        "representation_transition": wrist_evidence,
        "scene": {
            "backend": backend.backend_type,
            "num_envs": num_envs,
            "sim_dt": sim_dt,
            "num_steps": num_steps,
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "nkey": int(model.nkey),
            "verified_file_count": verified_file_count,
            "named_frames": dict(zip(frame_names, body_ids.tolist(), strict=True)),
            "object": {
                "root_joints": [b["root_joint"] for b in request["objects"].values()],
                "root_qpos_addresses": root_addresses,
                "hinge_qpos_addresses": hinge_addresses,
            },
        },
        "lifecycle": {
            "reset_contract": "explicit_set_state_from_reference_initial_keyframe",
            "initial_set_state_max_qpos_error": initial_error,
            "named_initial_state_max_error": max(named_errors.values()),
            "perturbed_max_qpos_error": perturbed_error,
            "selected_reset_max_qpos_error": selected_reset_error,
            "post_step_max_abs_qpos": float(np.max(np.abs(stepped_qpos))),
            "post_step_max_abs_qvel": float(np.max(np.abs(stepped_qvel))),
        },
    }
    write_json(Path(request_path).resolve().parent / "worker_result.json", result)
    return result


def _verify_scene_file_hashes(scene_xml: Path, manifest_path: Path) -> int:
    """Recompute every manifest-bound scene hash before runtime loading.

    Args:
        scene_xml: Materialized MJCF path expected in the manifest directory.
        manifest_path: Scene manifest containing relative file hashes.

    Returns:
        Number of verified scene and asset files.
    """
    if manifest_path.parent != scene_xml.parent:
        raise ValueError("scene XML and manifest must share one scene directory")
    manifest = read_json(manifest_path)
    files = mapping(manifest.get("files"), "scene manifest files")
    if not files:
        raise ValueError("scene manifest must bind at least one file")
    for relative_text, raw_record in files.items():
        relative = Path(str(relative_text))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"scene manifest file path is not scoped: {relative}")
        path = manifest_path.parent / relative
        record = mapping(raw_record, f"scene file record {relative}")
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            raise ValueError(f"scene file hash differs from manifest: {relative}")
    if "scene.xml" not in files or scene_xml != manifest_path.parent / "scene.xml":
        raise ValueError("scene manifest must bind the requested scene.xml")
    return len(files)


def _runtime_versions() -> dict[str, object]:
    """Collect exact benchmark runtime versions relevant to the scene smoke.

    Args:
        None.

    Returns:
        Python executable and package versions.
    """
    packages = ("unilab", "unisim-core", "mujoco", "mjbatch-uni", "numpy")
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
