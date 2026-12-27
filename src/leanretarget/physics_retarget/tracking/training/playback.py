"""Checkpoint playback (video and Viser replay) for bench-native TRACKING UniLab policies.

A ``playback_final`` nominal environment replays one full checkpoint (actor,
critic, and observation normalizers) with the scene gravity, no pushes, no
randomization, no RSI, and deterministic inference.

It is a diagnostic product.  It never replaces an independent EvaluationBackend
physical rollout and never feeds benchmark metrics.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leanretarget.contracts import PolicySpec
from leanretarget.fields import boolean, file_sha256, positive_int, text
from leanretarget.physics_retarget.tracking.training.reference_video import ReferenceOverlayOptions

PLAYBACK_FINAL_PROFILE = "nominal_final"


def _camera_kwargs(
    environment: object, camera: Mapping[str, object], *, header_height: int = 0,
) -> dict[str, object]:
    """Fit a static reference view or use an explicitly configured root tracker.

    Args:
        environment: Method-local task holding its selected reference program.
        camera: Validated shared camera settings.
        header_height: Image rows reserved for diagnostic text.

    Returns:
        Keyword arguments accepted by UniSim's MuJoCo playback renderer.
    """
    result = {
        "cam_distance": camera["distance"],
        "cam_elevation": camera["elevation"],
        "cam_azimuth": camera["azimuth"],
        "cam_tracking": camera["tracking"],
    }
    if camera["tracking"]:
        result.update(cam_tracking_env_idx=0, cam_tracking_extra_envs=0)
    elif camera["lookat"] is not None and camera["distance"] is not None:
        result["cam_lookat"] = camera["lookat"]
    else:
        from leanretarget.physics_retarget.tracking.training.camera import reference_camera

        result.update(reference_camera(environment._program, camera, header_height=header_height))
    logging.getLogger(__name__).info("Video camera: %s", result)
    return result


@dataclass(frozen=True, slots=True)
class CheckpointPlayOptions:
    """Explicit nominal-final checkpoint play recipe."""

    steps: int | None = None
    num_envs: int = 1
    profile: str = PLAYBACK_FINAL_PROFILE
    video_path: str | None = None
    observation_noise: bool = False
    observation_lag: bool = False
    # Outputs of one play: an mp4 and/or an interactive Viser replay of the first world.
    video: bool = True
    viser: bool = False
    viser_host: str = "127.0.0.1"
    viser_port: int = 17831

    def __post_init__(self) -> None:
        if self.steps is not None:
            positive_int(self.steps, "checkpoint play steps")
        positive_int(self.num_envs, "checkpoint play num_envs")
        if self.profile != PLAYBACK_FINAL_PROFILE:
            raise ValueError(f"checkpoint play profile must be '{PLAYBACK_FINAL_PROFILE}'")
        if self.video_path is not None and (
            not isinstance(self.video_path, str) or not self.video_path.strip()
        ):
            raise ValueError("checkpoint play video_path must be a non-empty string or None")
        for label, value in (
            ("observation_noise", self.observation_noise),
            ("observation_lag", self.observation_lag),
            ("video", self.video),
            ("viser", self.viser),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"checkpoint play {label} must be a boolean")
        if not (self.video or self.viser):
            raise ValueError("checkpoint play needs video or viser output")
        text(self.viser_host, "checkpoint play viser_host")
        if not 0 < positive_int(self.viser_port, "checkpoint play viser_port") < 65536:
            raise ValueError("checkpoint play viser_port must be a TCP port")

    def to_mapping(self) -> dict[str, object]:
        return {
            "steps": self.steps,
            "num_envs": self.num_envs,
            "profile": self.profile,
            "video_path": self.video_path,
            "observation_noise": self.observation_noise,
            "observation_lag": self.observation_lag,
            "video": self.video,
            "viser": self.viser,
            "viser_host": self.viser_host,
            "viser_port": self.viser_port,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "CheckpointPlayOptions":
        expected = {
            "steps",
            "num_envs",
            "profile",
            "video_path",
            "observation_noise",
            "observation_lag",
            "video",
            "viser",
            "viser_host",
            "viser_port",
        }
        if set(value) != expected:
            raise ValueError(
                "checkpoint play options must contain exactly " + ", ".join(sorted(expected))
            )
        return cls(
            steps=None
            if value["steps"] is None
            else positive_int(value["steps"], "checkpoint play steps"),
            num_envs=positive_int(value["num_envs"], "checkpoint play num_envs"),
            profile=text(value["profile"], "checkpoint play profile"),
            video_path=_optional_text(value["video_path"], "checkpoint play video_path"),
            observation_noise=boolean(
                value["observation_noise"], "checkpoint play observation_noise"
            ),
            observation_lag=boolean(value["observation_lag"], "checkpoint play observation_lag"),
            video=boolean(value["video"], "checkpoint play video"),
            viser=boolean(value["viser"], "checkpoint play viser"),
            viser_host=text(value["viser_host"], "checkpoint play viser_host"),
            viser_port=positive_int(value["viser_port"], "checkpoint play viser_port"),
        )


def record_policy_video(
    *,
    environment: object,
    wrapped: object,
    policy: Callable[[object], object],
    steps: int | None,
    video_path: Path,
    torch_module: object,
    camera: Mapping[str, object] | None = None,
    reference_overlay: ReferenceOverlayOptions | None = None,
) -> int:
    """Record one deterministic policy rollout through UniLab's playback contract.

    The caller owns the environment lifecycle; this helper only drives
    ``run_playback`` and verifies that the video file was produced. The initial
    reset starts at reference frame zero; later resets keep the caller's RSI recipe.

    Args:
        environment: UniLab task owning the scene and reference program.
        wrapped: Policy observation/action wrapper.
        policy: Callable producing actions from observations.
        steps: Number of control steps, or None for the complete task reference.
        video_path: Destination video file.
        torch_module: Torch runtime providing inference mode.
        camera: Validated method camera settings; None keeps renderer defaults.
        reference_overlay: Optional ghosts, diagnostics and terminal holds.

    Returns:
        Actual control-step count; the video is written to video_path.
    """
    if steps is None:
        program = environment._program
        # Action references control intervals between N states; direct kinematic
        # tracking consumes N targets. Use the cropped/resampled task reference.
        steps = program.frame_count - int(program.has_action_reference)
    gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    if gl not in {"egl", "osmesa"}:
        raise RuntimeError("headless MuJoCo video recording requires MUJOCO_GL=egl or osmesa")
    from leanretarget.physics_retarget.tracking.backend.device import configure_egl_device

    configure_egl_device(wrapped.device)
    output = Path(video_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    def initialize() -> object:
        """Start the clip at the sequence origin without changing later resets."""
        reference_start = environment._validation_reference_start
        environment._validation_reference_start = 0
        try:
            return wrapped.reset()[0]
        finally:
            environment._validation_reference_start = reference_start

    header_height = (
        58 + 48 * environment.num_envs
        if camera is not None and reference_overlay is not None and reference_overlay.mode != "off"
        else 0
    )
    camera_kwargs = (
        _camera_kwargs(environment, camera, header_height=header_height)
        if camera is not None else None
    )
    with torch_module.inference_mode():
        if reference_overlay is None or reference_overlay.mode == "off":
            recorded = environment.run_playback(
                initialize=initialize,
                step=lambda observation: wrapped.step(policy(observation))[0],
                num_steps=steps,
                output_video=output,
                headless=True,
                record_video=True,
                camera_kwargs=camera_kwargs,
            )
        else:
            from leanretarget.physics_retarget.tracking.training.reference_render import (
                reference_mesh_rendering,
            )
            from leanretarget.physics_retarget.tracking.training.reference_video import (
                ReferenceVideo,
            )

            video = ReferenceVideo(environment, reference_overlay)
            previous_capture = environment._video_capture
            environment._video_capture = video.capture
            try:
                observation = initialize()
                for _ in range(steps):
                    observation = wrapped.step(policy(observation))[0]
            finally:
                environment._video_capture = previous_capture
            with reference_mesh_rendering():
                recorded = video.session.render_snapshots(
                    output_video=output,
                    camera=camera_kwargs,
                    on_frame=video.annotate,
                )
    if recorded is None or not output.is_file():
        raise RuntimeError(f"UniLab playback did not produce a video at {output}")
    return steps


# Training failure conditions, recorded for the replay; reaching the demo end is not one.
FAILURE_TERMS = (
    "object_deviation", "object_orientation", "object_joint", "table_contact",
    "non_finite_observation",
)


@dataclass(frozen=True, slots=True)
class PolicyStates:
    """Generalized coordinates of the first world after reset and every control step."""

    scene_xml: Path
    timestamps: np.ndarray
    qpos: np.ndarray
    reference_qpos: np.ndarray
    # (control step, failure terms) of the first training failure, or None.
    first_failure: tuple[int, tuple[str, ...]] | None


def record_policy_states(
    *,
    environment: object,
    wrapped: object,
    policy: Callable[[object], object],
    steps: int | None,
    torch_module: object,
) -> PolicyStates:
    """Run the deterministic policy once from reference frame zero and keep every state.

    The environment must continue after failures (``continue_after_failure``), so a
    training failure is recorded and the simulation goes on to the reference end.
    """
    program = environment._program
    if steps is None:
        steps = program.frame_count - int(program.has_action_reference)
    backend = environment._reader.backend

    def qpos() -> np.ndarray:
        # The first world of the backend's generalized state, wherever it lives.
        value = backend.get_state_views(("qpos",))["qpos"][0]
        return value.detach().cpu().numpy().astype(np.float64)

    autoreset = environment._autoreset
    reference_start = environment._validation_reference_start
    environment.set_autoreset(False)
    environment._validation_reference_start = 0
    states, failure = [], None
    try:
        with torch_module.inference_mode():
            observation = wrapped.reset()[0]
            states.append(qpos())
            for step in range(steps):
                observation = wrapped.step(policy(observation))[0]
                states.append(qpos())
                masks = environment._tracking_step.get("termination_masks") or {}
                names = tuple(
                    name for name in FAILURE_TERMS if name in masks and bool(masks[name][0])
                )
                if names and failure is None:
                    failure = (step, names)
                if "demo_end" in masks and bool(masks["demo_end"][0]):
                    break
    finally:
        environment.set_autoreset(autoreset)
        environment._validation_reference_start = reference_start
    qpos_frames = np.stack(states)
    control_dt = float(program.sim_dt) * int(program.control_decimation)
    return PolicyStates(
        scene_xml=Path(program.scene_xml),
        timestamps=np.arange(len(qpos_frames)) * control_dt,
        qpos=qpos_frames,
        reference_qpos=reference_qpos(program, qpos_frames),
        first_failure=failure,
    )


def reference_qpos(program: object, qpos: np.ndarray) -> np.ndarray:
    """Write the program's reference robot and object state into recorded qpos frames.

    Frame k holds reference frame k (the last one once the reference ends); coordinates
    the reference does not set keep their recorded values.
    """
    import mujoco

    from leanretarget.physics_retarget.tracking.terms.joint_layout import model_columns

    model = mujoco.MjModel.from_xml_path(str(program.scene_xml))
    if qpos.shape[1] != model.nq:
        raise ValueError("recorded qpos does not match the task scene")
    frames = np.minimum(np.arange(len(qpos)), program.frame_count - 1)
    result = qpos.copy()
    robot, _ = model_columns(model, program.robot_joint_names)
    result[:, robot] = np.asarray(program.robot_q)[frames]
    if program.object_joint_names:
        joints, _ = model_columns(model, program.object_joint_names)
        result[:, joints] = np.asarray(program.object_q)[frames]
    roots = program.object_roots or (
        (program.object_instance_id, program.object_root_body, program.object_root_joint),
    )
    poses = np.asarray(program.object_root_pose).reshape(program.frame_count, len(roots), 7)
    for column, (_, _, joint) in enumerate(roots):
        if not joint or int(model.joint(joint).type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue  # A fixed object stays where the scene puts it.
        address = int(model.joint(joint).qposadr[0])
        result[:, address:address + 7] = poses[frames, column]
    return result


def serve_policy_states(states: PolicyStates, options: CheckpointPlayOptions, title: str) -> None:
    """Block in a Viser replay of recorded policy states until interrupted."""
    from leanretarget.visualization.player import play
    from leanretarget.visualization.rollout import rollout_scene

    if states.first_failure is None:
        verdict = "No training failure during the recorded steps."
    else:
        step, names = states.first_failure
        verdict = (
            f"First training failure at control step `{step}` "
            f"(t = `{states.timestamps[step + 1]:.3f}` s): `{', '.join(names)}`; "
            "the replay continues without reset."
        )
    scene = rollout_scene(
        states.scene_xml, states.timestamps, states.qpos, states.reference_qpos,
        title=title, description=verdict,
    )
    play(scene, options.viser_host, options.viser_port)


def play_checkpoint(
    *,
    task_spec_path: Path,
    checkpoint_path: Path,
    policy: PolicySpec,
    trainer_configuration: Mapping[str, object],
    options: CheckpointPlayOptions,
    device: str,
    sim_backend: str = "mujoco",
    mjwarp_nconmax: int | None = None,
    mjwarp_njmax: int | None = None,
    camera: Mapping[str, object] | None = None,
    reference_overlay: ReferenceOverlayOptions | None = None,
) -> dict[str, object]:
    """Replay one full training checkpoint under the nominal-final profile.

    Args:
        task_spec_path: Materialized scene and reference program specification.
        checkpoint_path: Full FlashSAC checkpoint to restore.
        policy: Expected policy observation and action contract.
        trainer_configuration: Training configuration used to rebuild the actor.
        options: Nominal-final playback recipe and output destination.
        device: Torch device for policy inference.
        sim_backend: Simulator used by the training checkpoint.
        mjwarp_nconmax: Training backend contact capacity, or its default.
        mjwarp_njmax: Training backend constraint capacity, or its default.
        camera: Validated settings shared with checkpoint playback video.
        reference_overlay: Optional reference display drawn over the video.

    Returns:
        Metadata describing the completed play. With Viser enabled the replay blocks
        until interrupted, after the simulator has been closed.
    """
    import torch
    from unilab.rl.adapters.rsl_rl.vec_env import RslRlVecEnvAdapter

    from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import (
        checkpoint_actor,
        network_config,
    )
    from leanretarget.physics_retarget.tracking.backend.device import configure_process_device
    from leanretarget.physics_retarget.tracking.registry import make_task
    from leanretarget.physics_retarget.tracking.task_spec import load_task_program

    if options.video and options.video_path is None:
        raise ValueError("checkpoint play video requires a video path")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"policy checkpoint does not exist: {checkpoint}")
    configure_process_device(sim_backend, device)
    environment = make_task(
        task_spec_path,
        device=device,
        sim_backend=sim_backend,
        num_envs=options.num_envs,
        env_cfg_override={
            "mjwarp_nconmax": mjwarp_nconmax,
            "mjwarp_njmax": mjwarp_njmax,
            "mode": "playback_final",
            "observation_noise": options.observation_noise,
            "observation_lag": options.observation_lag,
            # Playback checks observations on the host, which a captured CUDA graph cannot.
            "collector_step_graph": False,
            # The Viser replay records a training failure and runs on to the reference end;
            # the video then does the same instead of restarting at the failure.
            "continue_after_failure": options.viser,
        },
    )
    try:
        wrapped = RslRlVecEnvAdapter(environment, device=device)
        actor = checkpoint_actor(
            network_config(load_task_program(task_spec_path), trainer_configuration),
            torch.load(checkpoint, map_location="cpu", weights_only=False),
        ).to(device)

        def inference(observations):
            # RslRlVecEnvAdapter renames the native "obs" group to "actor".
            return actor(observations["actor"])

        observation_name = policy.observation_names[0]
        if (int(wrapped.num_obs),) != tuple(policy.observation_shapes[observation_name]):
            raise ValueError("checkpoint policy observation width does not match the task")
        if len(policy.action_names) != int(wrapped.num_actions):
            raise ValueError("checkpoint policy action width does not match the task")
        recorded_steps, states = None, None
        if options.video:
            recorded_steps = record_policy_video(
                environment=environment,
                wrapped=wrapped,
                policy=inference,
                steps=options.steps,
                video_path=Path(options.video_path),
                torch_module=torch,
                camera=camera,
                reference_overlay=reference_overlay,
            )
        if options.viser:
            states = record_policy_states(
                environment=environment,
                wrapped=wrapped,
                policy=inference,
                steps=options.steps,
                torch_module=torch,
            )
            recorded_steps = len(states.qpos) - 1
    finally:
        environment.close()
    summary = {
        "profile": options.profile,
        "sim_backend": sim_backend,
        "video_path": (
            str(Path(options.video_path).expanduser().resolve()) if options.video else None
        ),
        "viser": (
            {"host": options.viser_host, "port": options.viser_port} if options.viser else None
        ),
        "first_failure": (
            None if states is None or states.first_failure is None
            else {"step": states.first_failure[0], "terms": list(states.first_failure[1])}
        ),
        "steps": recorded_steps,
        "num_envs": options.num_envs,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "observation_noise": options.observation_noise,
        "observation_lag": options.observation_lag,
    }
    if states is not None:
        serve_policy_states(states, options, title=checkpoint.name)
    return summary


def _optional_text(value: object, label: str) -> str | None:
    if value is None:
        return None
    return text(value, label)


__all__ = [
    "CheckpointPlayOptions",
    "PLAYBACK_FINAL_PROFILE",
    "PolicyStates",
    "play_checkpoint",
    "record_policy_states",
    "record_policy_video",
    "reference_qpos",
    "serve_policy_states",
]
