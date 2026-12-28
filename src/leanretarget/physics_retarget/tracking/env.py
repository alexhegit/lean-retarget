"""Manager-based bench-native TRACKING over one materialized scene job.

The task reaches the simulator only through UniLab's public surface: the
manager-scene entities, the scene read plan and the reset transaction. Backend
identity stays in the selected Hydra ``rl_train.simulator`` config.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from unilab.base.reset_selection import is_reset_selection
from unilab.base.scene import SceneCfg
from unilab.base.torch_env import TorchEnvState
from unilab.envs.manager_based_rl_env import (
    ManagerBasedRlEnv,
    ManagerBasedRlEnvCfg,
    make_manager_based_rl_env,
)

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.fields import mapping, read_json
from leanretarget.physics_retarget.tracking.backend.numerics import (
    NumericalStep,
    check_physics,
    finite_physics,
    identity_quaternion,
)
from leanretarget.physics_retarget.tracking.backend.state import (
    TaskStateReader,
    merge_rows_,
    root_state_valid,
    tracking_body_names,
)
from leanretarget.physics_retarget.tracking.backend.step_graph import ScalarSink, StepLog
from leanretarget.physics_retarget.tracking.entities import (
    PARKED,
    ROBOT,
    SUPPORTS,
    SceneNames,
    object_entity_name,
    parked_pose_joints,
    parked_scalar_joints,
    pose_entity_names,
    pose_joints,
    read_joint_limits_by_name,
    scalar_joints,
    tracking_entities,
)
from leanretarget.physics_retarget.tracking.task_spec import (
    TrackingTaskProgram,
    load_task_program,
)
from leanretarget.physics_retarget.tracking.terms.contacts import (
    ContactScores,
    ContactSensorBinding,
    has_contact_sensors,
    refresh_contact_sensors,
)
from leanretarget.physics_retarget.tracking.terms.control import actuator_indices
from leanretarget.physics_retarget.tracking.terms.episode_log import EpisodeLog, count_outcomes
from leanretarget.physics_retarget.tracking.terms.guided_starts import GuidedStartWindows
from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout, model_columns
from leanretarget.physics_retarget.tracking.terms.reset import (
    SuccessStartSampler,
    UniformStartSampler,
)
from leanretarget.physics_retarget.tracking.terms.segment_diagnostics import SegmentDiagnostics
from leanretarget.physics_retarget.tracking.terms.tensor_math import (
    quaternion_rotation_error,
    reference_indices,
    rotate_vectors_wxyz,
    without_axis_rotation,
)
from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
    NativeObservationBuffer,
    body_frame_pose,
    body_frame_twist,
    build_joint_group_observation,
    wrist_reference_twist,
)
from leanretarget.physics_retarget.tracking.terms.tensor_reward import (
    FLASHCHORD_REWARD_INPUTS,
    FLASHCHORD_REWARD_TERMS,
    JointTargetHistory,
    _group_means,
)
from leanretarget.physics_retarget.tracking.terms.wrench import BodyWrench
from leanretarget.scene.mujoco_xml import preserve_unisim_mesh_hull_limits

# Domain-randomization groups whose schedule may be "reset"; the others never stage on reset.
_RESET_SCHEDULED_RANDOMIZATION = (
    "material", "object_mass", "object_com", "actuator_gains", "joint_damping",
    "joint_armature", "joint_frictionloss",
)


def masked_reset_supported(cfg, program, backend, device) -> bool:
    """Whether UniLab's fixed-shape masked autoreset may replace the row-indexed reset.

    ``TorchEnv`` reads its public ``autoreset_cuda_graph`` switch once, in the
    constructor, so this is decided before it runs. The masked reset needs the
    CUDA step graphs' feature set, a reset whose samplers draw on the device,
    and nothing that is staged from the host on a reset: reset randomization,
    object forces or per-start outcome statistics.
    """
    from leanretarget.physics_retarget.tracking.terms.randomization import (
        object_force_disturbance_terms,
    )

    dr = program.phase_six["domain_randomization"]
    extensions = program.reward_extensions
    training = cfg.mode == "training"
    episodes = training and cfg.collect_training_episodes
    failure = program.lifecycle["failure_sampling"]
    rsi = program.lifecycle["rsi"]["enabled"]
    device_starts = (
        episodes and rsi and failure["enabled"] and failure.get("mode") == "supermimic_sampling"
    )
    return (
        device.type == "cuda"
        and not (training and cfg.reset_stabilization is not None)
        and not (episodes and cfg.voc_curriculum is not None)
        and not (training and dr["action_lag"]["enabled"])
        and not object_force_disturbance_terms(program.phase_six, cfg.mode)
        and not (has_contact_sensors(backend) and program.contact_sensor_extra_forward)
        and not (
            extensions.contact_active
            or extensions.contact_flashchord_active
        )
        # Every other start sampler draws on the host.
        and (device_starts or not rsi or cfg.mode == "playback_final")
        and not any(
            dr[key]["enabled"] and dr[key].get("schedule", "reset") == "reset"
            for key in _RESET_SCHEDULED_RANDOMIZATION
        )
        and not (training and dr["object_force"]["enabled"])
    )


@dataclass
class ReferenceTrackingCfg(ManagerBasedRlEnvCfg):
    """Job-local configuration for the TRACKING tracking task.

    ``observation_noise`` and ``observation_lag`` are the explicit
    ``playback_final`` profile switches; training and evaluation modes keep
    following the materialized observation contract.
    """

    task_spec_path: str | None = None
    scene: SceneCfg | None = field(default_factory=SceneCfg)
    max_episode_seconds: float | None = 1.0
    device: str = "cpu"
    mode: str = "training"
    playback_physics_hz: int | None = None
    # Playback only: amplitudes of the held object disturbance (see ``disturbance_wrench``).
    playback_disturbance: dict | None = None
    # Videos retain training physics but skip training sampling, cutoffs and outcomes.
    collect_training_episodes: bool = True
    observation_noise: bool = False
    observation_lag: bool = False
    record_reference_steps: bool = False
    # Where the state at a numerical failure is saved; None: numerical_failures/ in the working
    # directory.
    numerical_failure_dir: str | None = None
    # Playback only: training failure conditions are recorded in the termination masks but
    # do not end the episode, which then runs to the reference end or the step limit.
    continue_after_failure: bool = False
    segment_diagnostics: bool = False
    collector_horizon_steps: int | None = None
    reset_stabilization: dict | None = None
    # Resolved curriculum.voc: {"schedule": [[iteration, scale], ...], "voc", "finger_openness"}.
    voc_curriculum: dict | None = None
    # Capture the collector's fixed-shape action and post-physics segments as one
    # CUDA graph each (DEVICE_RESIDENT backends; unsupported tasks stay eager).
    collector_step_graph: bool = True
    # Opt-in: hand the whole autoreset to UniLab's masked reset and capture it as
    # one CUDA graph (tasks with step-graph support whose reset recipe draws on the
    # device, see ``masked_reset_supported``). The reset then draws for every row
    # and the lifecycle random source is a CUDA generator, so training trajectories
    # differ from the row-indexed reset.
    collector_reset_graph: bool = False

class ReferenceTracking(ManagerBasedRlEnv):
    """Reference tracking with task-specific adapters around UniLab Managers."""

    # Only tasks that park a robot hand they do not use replace these.
    _parked_actuators = None
    _parked_servo_targets = ()
    _parked = None
    _wrist_velocity_rewarded = False
    # Only tasks with hand terminations or wrist pose rewards replace this.
    _hand_errors = False
    # Only success_guided_sampling training tasks replace this.
    _guided_starts: GuidedStartWindows | None = None
    # Only supermimic_sampling training tasks replace these.
    _return_sampler = None
    _return_pending = None
    _return_facts = None
    # Only VOC curriculum training tasks replace these.
    _voc_schedule = None
    _finger_openness = None
    # Set in __init__ only when one of the contact rewards is enabled.
    _contact_scores: ContactScores | None = None
    _flashchord_contact = None
    # Carriers of the captured step segments. None on the eager path and on
    # constructor-free task shells, like the fixed-shape flags of ``TorchEnv``.
    _step_graph = None
    _scalar_sink: ScalarSink | None = None
    # Numerics of the latest masked reset, kept for its failure dump.
    _reset_numerics = None
    # Defaults for hosts that build the task without running __init__ (the reset unit
    # tests); the masked reset creates the real objects in __init__.
    _lifecycle_generator = None
    _masked_reset_ids = None
    _mixture_reset_counts = None
    _pending_raw_action: torch.Tensor | None = None
    _target_lpf = None
    _previous_finger_velocity: torch.Tensor | None = None
    _tracking_log: StepLog | None = None

    def __init__(
        self,
        cfg: ReferenceTrackingCfg,
        backend: object,
        num_envs: int,
        program: TrackingTaskProgram | None = None,
    ) -> None:
        """Bind one UniLab manager scene to its finite job-local reference program.

        UniLab's public factory calls this signature with ``(cfg, backend,
        num_envs)`` after building the backend from the scene's entity selectors.

        Args:
            cfg: Materialized UniLab environment configuration.
            backend: Materialized UniSim backend with body-state support.
            num_envs: Number of vectorized environments.
            program: Validated finite TRACKING task program; loaded from the
                task spec when omitted.

        Returns:
            None.
        """
        self._program = program = (
            load_task_program(cfg.task_spec_path) if program is None else program
        )
        # UniLab reads its public fixed-shape switch once, in the base constructor:
        # the masked autoreset then runs on every step and is captured as one CUDA graph.
        cfg.autoreset_cuda_graph = (
            bool(cfg.collector_step_graph) and bool(cfg.collector_reset_graph)
            and masked_reset_supported(
                cfg, program, backend,
                self._resolve_runtime_device(
                    backend.get_tensor_capabilities(), cfg.collector_tensor_device,
                ),
            )
        )
        super().__init__(cfg, backend, num_envs)
        self._rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed())
        # Optional method-owned capture, called after every physics step of a control period.
        self.physics_step_observer = None
        self._bind_assistance(cfg, program)
        self._bind_entities(backend, program)
        self._initial_reset_pending = True
        self._tracking_failed = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._training_episodes = torch.zeros_like(self._tracking_failed)
        self._full_sequence_episodes = torch.zeros_like(self._tracking_failed)
        self._full_sequence_probability = (
            program.lifecycle["full_sequence_probability"]
            if self._collect_training_episodes else 0.0
        )
        self._episode_log = EpisodeLog()
        self._video_capture = None
        self._numerical_bad_total = 0
        self._numerical_transition_total = 0
        self._reset_nonfinite_count = 0
        self._numerical_dumped = False
        control_model = self._bind_control(backend, program)
        self._wrist_count = len(program.wrist_body_names)
        self._control_log: dict[str, float] = {}
        self._tracking_names = tuple(program.tracking_parts)
        # On the device, because the captured graphs use it.
        axis = program.ignored_rotation_axis
        self._ignored_rotation_axis = None if axis is None else torch.tensor(
            axis, device=self.device, dtype=torch.float32,
        )
        self._contact_bindings = tuple(
            ContactSensorBinding(**binding) for binding in program.contact_sensor_bindings
        )
        self._has_contact_sensors = has_contact_sensors(backend)
        layout = self._layout
        self._joint_groups = {
            group: [program.robot_joint_names.index(name) for name in names]
            for group, names in program.robot_joint_groups.items()
        }
        hand_joints = self._joint_groups["hand"]
        # Device index of the hand joints; the captured step cannot upload NumPy indices.
        self._hand_indices = torch.as_tensor(
            layout.q_indices(hand_joints), dtype=torch.long, device=self.device,
        )
        self._hand_dofs = torch.as_tensor(
            layout.v_indices(hand_joints), dtype=torch.long, device=self.device,
        )
        self._wrist_velocity_rewarded = bool(
            {"wrist_linear_velocity_error", "wrist_angular_velocity_error"}
            & program.reward_extensions.hand_errors
        )
        if hand_joints and "finger_joint_error" in program.reward_extensions.hand_errors:
            self._previous_finger_velocity = torch.zeros(
                (num_envs, len(self._hand_dofs)), device=self.device
            )
        # Joint-position intervals start at the sampled physical state.
        self._reference_start_indices = torch.zeros(
            num_envs, dtype=torch.int64, device=self.device,
        )
        # Validation may request a deterministic full-demo reset while
        # normal training keeps the configured RSI sampler unchanged.
        self._validation_reference_start: int | None = None
        self._bind_start_sampling(cfg, program)
        scene = read_json(program.scene_manifest)
        self._object_q_limits = torch.as_tensor(
            self._object_joint_limits(program, scene), dtype=torch.float32, device=self.device,
        )
        self._bind_observation(cfg, program)
        tracked = tuple(tracking_body_names(program))
        _validate_materialized_scene(
            backend, program, tuple(self._scene_names.body_id(name) for name in tracked)
        )
        self._bind_randomization(cfg, program, scene, control_model)
        self._randomization.validate(backend.get_dr_capabilities())
        self._bind_reference(program)
        self._bind_target_history(program)
        self._bind_object_wrenches(cfg, backend, program, control_model)
        self._bind_reader(backend, program, control_model)
        self._observation_cache = None
        self._current_reset_info = None
        if cfg.collector_step_graph and self._step_graph_supported():
            from leanretarget.physics_retarget.tracking.task_graph import TaskStepGraph

            self._step_graph = TaskStepGraph(self)
        if self.masked_autoreset:
            self._require_masked_reset()

    def _bind_assistance(self, cfg, program):
        """Reset holds, roll-in and the VOC curriculum: how long and how strongly they assist."""
        num_envs = self.num_envs
        from leanretarget.physics_retarget.tracking.terms.object_recovery import (
            recovery_step_count,
        )

        self._recovery_steps = (
            recovery_step_count(cfg.reset_stabilization, 1.0 / program.task_fps)
            if cfg.mode == "training" and cfg.reset_stabilization is not None else 0
        )
        self._roll_in = bool(
            self._recovery_steps and cfg.reset_stabilization["mode"] == "voc_roll_in"
        )
        self._recovery_lengths = torch.full(
            (num_envs,), self._recovery_steps, dtype=torch.int64, device=self.device,
        )
        self._target_start_indices = torch.zeros_like(self._recovery_lengths)
        self._roll_in_reached = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        recovery_observation = program.lifecycle["recovery_observation"]
        self._recovery_observation = recovery_observation == "recovery_remaining"
        self._roll_in_observation = recovery_observation == "is_reset_recovery"
        self._recovery = None
        self._collect_training_episodes = (
            cfg.mode == "training" and cfg.collect_training_episodes
        )
        voc_curriculum = cfg.voc_curriculum if self._collect_training_episodes else None
        self._voc_schedule = None if voc_curriculum is None else voc_curriculum["schedule"]
        self._finger_openness = (
            None if voc_curriculum is None else voc_curriculum["finger_openness"]
        )
        # Curriculum target scale: a 0-d device tensor updated in place, and its host copy.
        self._voc_stage = 0
        self._voc_target = 0.0 if self._voc_schedule is None else self._voc_schedule[0][1]
        self._voc_scale = torch.tensor(self._voc_target, device=self.device)

    def _bind_entities(self, backend, program):
        """UniLab entities of the robot, the objects and the static supports."""
        self._scene_names = scene_names = SceneNames(program)
        # Object bodies keep one column each across every object, in body order.
        self._object_groups = scene_names.object_body_groups()
        self._object_body_names = scene_names.object_bodies()
        entities = self.scene
        self._robot = entities[ROBOT]
        self._supports = entities[SUPPORTS]
        self._layout = JointLayout(program.robot_joint_units, device=self.device)
        self._pose_entities = tuple(entities[name] for name in pose_entity_names(program))
        self._pose_servo_bodies = tuple(
            str(program.pose_servos[name]["body"]) for name in pose_joints(program)
        )
        if self._pose_servo_bodies:
            self._configure_pose_servos(backend, program)
        self._objects = tuple(
            entities[object_entity_name(index, len(self._object_groups))]
            for index in range(len(self._object_groups))
        )

    def _bind_control(self, backend, program):
        """Actuator order, target and joint limits, the parked hand; returns the compiled model."""
        from leanretarget.physics_retarget.tracking.terms.control import (
            position_control_model,
            target_low_pass,
        )
        from leanretarget.physics_retarget.tracking.terms.control_diagnostics import (
            PositionControlDiagnostics,
        )

        self._target_lpf = target_low_pass(program, self._layout)
        control_model, self._target_limited = position_control_model(
            program, backend.get_scene_model_file(),
        )
        layout = self._layout
        scalar_q = layout.scalar_q.cpu().numpy()
        # Targets and limits are q-layout; actuator and joint ranges bound the scalar joints.
        active_actuators = actuator_indices(control_model, scalar_joints(program))
        ctrl_range = np.tile([-np.inf, np.inf], (layout.nq, 1))
        ctrl_range[scalar_q] = control_model.actuator_ctrlrange[active_actuators]
        self._ctrl_range = torch.as_tensor(ctrl_range, dtype=torch.float32, device=self.device)
        self._configure_parked(program, control_model, active_actuators)
        self._scalar_joint_ids = joint_ids = np.array([
            control_model.joint(name).id
            for name, unit in zip(program.robot_joint_names, program.robot_joint_units)
            if unit != POSE_UNIT
        ])
        q_limits = np.tile([-np.inf, np.inf], (layout.nq, 1))
        q_limits[scalar_q] = np.where(
            control_model.jnt_limited[joint_ids, None],
            control_model.jnt_range[joint_ids], [-np.inf, np.inf],
        )
        self._robot_q_limits = torch.as_tensor(q_limits, dtype=torch.float32, device=self.device)
        # A row with invalid physics reads this robot state: zero, unit pose quaternions.
        self._robot_q_rest = 0.0
        if layout.has_pose:
            self._robot_q_rest = torch.zeros(layout.nq, device=self.device)
            self._robot_q_rest[layout.pose_q[:, 3]] = 1.0
        self._control_diagnostics = PositionControlDiagnostics(
            control_model, program, device=self.device,
        )
        if not self._target_limited and not self._control_diagnostics.sensor_names:
            raise ValueError("unlimited target scenes require control effort sensors")
        self._applied_joint_targets = None
        return control_model

    def _bind_start_sampling(self, cfg, program):
        """The random sources, reference noise and start sampler of training resets."""
        num_envs, layout = self.num_envs, self._layout
        self._lifecycle = program.lifecycle
        noise = self._lifecycle["reference_noise"]
        # Training resets from the reference only; videos and playback keep exact states.
        self._reference_noise = bool(noise["enabled"]) and self._collect_training_episodes
        self._robot_noise_scale = torch.tensor(layout.per_dof(
            noise["position_half_range_m"], noise["angle_half_range_rad"],
            lambda unit: (
                noise["position_half_range_m"] if unit == "m" else noise["angle_half_range_rad"]
            ),
        ), dtype=torch.float32, device=self.device)
        self._lifecycle_rng = np.random.default_rng(np.random.randint(0, 2**32))
        # The masked reset draws every lifecycle sample on the device, from a
        # generator seeded by the host stream. The row-indexed reset keeps its
        # host stream untouched.
        self._lifecycle_generator = None
        self._masked_reset_ids = None
        self._mixture_reset_counts = None
        if self.masked_autoreset:
            self._lifecycle_generator = torch.Generator(device=self.device).manual_seed(
                int(self._lifecycle_rng.integers(0, 2**63))
            )
            self._mixture_reset_counts = torch.zeros(2, dtype=torch.int64, device=self.device)
        failure = mapping(program.lifecycle["failure_sampling"], "failure_sampling")
        # Uniform starts, unless one of the two recipes below replaces them.
        self._start_sampler = UniformStartSampler(
            program.frame_count, self._lifecycle_rng, task_fps=program.task_fps,
        )
        adaptive = (
            failure["enabled"] and program.lifecycle["rsi"]["enabled"]
            and self._collect_training_episodes
        )
        if adaptive and failure.get("mode") == "success_guided_sampling":
            options = mapping(failure["success_guided_sampling"], "success_guided_sampling")
            horizon = options.get("success_horizon_steps")
            if (
                horizon is not None and cfg.collector_horizon_steps is not None
                and horizon > cfg.collector_horizon_steps
            ):
                raise ValueError(
                    "success_horizon_steps must not exceed collector_horizon_steps"
                )
            diagnostics = None
            if cfg.segment_diagnostics:
                diagnostics = SegmentDiagnostics(
                    program.frame_count, program.task_fps, horizon, self.device,
                )
            self._guided_starts = GuidedStartWindows(
                SuccessStartSampler(
                    program.frame_count, options, self._lifecycle_rng, task_fps=program.task_fps,
                ),
                num_envs, horizon, self.device, diagnostics,
            )
        elif cfg.segment_diagnostics and self._collect_training_episodes:
            raise ValueError(
                "segment_diagnostics requires success_guided_sampling with RSI during training"
            )
        if adaptive and failure.get("mode") == "supermimic_sampling":
            from leanretarget.physics_retarget.tracking.terms.supermimic_sampling import (
                SuperMimicReturnSampler,
                reward_step_ceiling,
            )

            control_dt = 1.0 / program.task_fps
            self._return_sampler = SuperMimicReturnSampler(
                frame_count=program.frame_count,
                task_fps=program.task_fps,
                num_envs=num_envs,
                # Same units as state.reward: dt-scaled weighted density.
                max_step_reward=reward_step_ceiling(
                    program.reward_scales, program.reward_extensions, control_dt=control_dt,
                ),
                options=failure["supermimic_sampling"],
                device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(
                    int(self._lifecycle_rng.integers(0, 2**63))
                ),
            )

    def _object_joint_limits(self, program, scene):
        """Limits of each object joint, from the scene manifest."""
        # The scene builder authors these named limits. UniSim's unnamed
        # get_joint_range table cannot be indexed by generalized qpos slots.
        physical = scene["physical_profile"]["parameters"]
        objects = scene.get("objects") or {program.object_instance_id: scene["object_bindings"]}
        parameters = {
            scene_name: (physical["objects"][instance] if "objects" in physical else physical)
            ["joints"][name]
            for instance, binding in objects.items()
            for name, scene_name in binding["joints"].items()
        }
        return np.asarray(
            [
                parameters[name]["limits"] or [-np.inf, np.inf]
                for name in program.object_joint_names
            ],
            dtype=np.float64,
        ).reshape(-1, 2)

    def _bind_observation(self, cfg, program):
        """The observation history buffer with its noise, bias and lag."""
        num_envs, layout = self.num_envs, self._layout
        contract = program.observation_contract
        observed_terms = {
            term["name"] for group in contract["layout"].values() for term in group["terms"]
        }
        if "table_contact_force" in observed_terms and (
            not program.table_sensor_names
            or len(program.table_sensor_names) != len(program.fingertip_bodies)
        ):
            raise ValueError("table_contact_force requires one table sensor per fingertip")
        noise = mapping(contract["noise"], "observation noise")
        lag = mapping(contract["lag"], "observation lag")
        lag_range = tuple(float(value) for value in lag["range_steps"])
        playback_final = cfg.mode == "playback_final"
        self._observation_buffer = NativeObservationBuffer(
            num_envs=num_envs,
            wrist_indices=np.asarray(layout.q_indices(self._joint_groups["wrist"])),
            hand_indices=np.asarray(layout.q_indices(self._joint_groups["hand"])),
            noise_enabled=(
                bool(cfg.observation_noise) if playback_final else bool(noise["enabled"])
            ),
            object_pos_scale=float(noise["object_pos_scale_m"]),
            object_joint_scale=float(noise["object_joint_scale_rad"]),
            object_orientation_scale=float(noise["object_orientation_scale_rad"]),
            robot_joint_scales=np.asarray(noise["robot_joint_pos_noise_scale"]),
            # Per-episode sensing offsets change the executed targets, so training only.
            bias_enabled=cfg.mode == "training" and bool(contract["bias"]["enabled"]),
            object_position_bias=float(contract["bias"]["object_position_half_range_m"]),
            object_orientation_bias=float(
                contract["bias"]["object_orientation_half_range_rad"]
            ),
            object_joint_bias=float(contract["bias"]["object_joint_half_range_rad"]),
            robot_joint_bias_scales=np.asarray(contract["bias"]["robot_joint_half_range_rad"]),
            lag_enabled=(bool(cfg.observation_lag) if playback_final else bool(lag["enabled"])),
            lag_range=(lag_range[0], lag_range[1]),
            lag_groups=tuple(lag["groups"]),
            lag_schedule=lag.get("schedule", "reset"),
            rng=self._rng,
            device=self.device,
            object_joint_count=len(program.object_joint_names),
            object_count=len(program.object_root_bodies),
            track_raw_actions="raw_action_history" in observed_terms,
            track_action_base="action_base_history" in observed_terms,
            action_width=layout.nv,
            pose_quaternion_columns=layout.pose_q[:, 3:].reshape(-1) if layout.has_pose else None,
            **{
                name: contract[name] for name in (
                    "object_history_length", "robot_history_length", "action_history_length"
                )
            },
        )

    def _bind_randomization(self, cfg, program, scene, control_model):
        """Domain randomization of the named bodies and joints, and the action lag."""
        num_envs, layout, scene_names = self.num_envs, self._layout, self._scene_names
        contract = program.observation_contract
        object_body_groups = self._object_groups
        object_body_ids = np.asarray(
            [scene_names.body_id(name) for name in self._object_body_names], dtype=np.intp
        )
        model_colliding = (
            (control_model.geom_contype != 0) | (control_model.geom_conaffinity != 0)
        )
        if len(np.unique(control_model.geom_priority[model_colliding])) > 1:
            # Mixed priorities replace MuJoCo's max-friction rule for contact pairs.
            raise ValueError("contact-pair friction randomization requires equal geom priority")
        from leanretarget.physics_retarget.tracking.terms.randomization import (
            ActionLag,
            NativeRandomization,
            object_body_extents,
        )

        dr = program.phase_six["domain_randomization"]
        self._action_lag = None
        if cfg.mode == "training" and dr["action_lag"]["enabled"]:
            self._action_lag = ActionLag(
                num_envs, layout.nq, dr["action_lag"]["range_steps"],
                device=self.device, rng=self._rng,
            )
        force_body = dr["object_force"].get("body_name")
        if force_body is not None and len(object_body_groups) > 1:
            raise ValueError("multi-object disturbance uses each root; set body_name=null")
        self._force_body_names = (
            (scene["object_bindings"]["part_bodies"][force_body],)
            if force_body is not None else program.object_root_bodies
        )
        self._randomization = NativeRandomization(
            program.phase_six,
            num_envs=num_envs,
            control_dt=1.0 / program.task_fps,
            device=self.device,
            robot=self._robot,
            objects=self._objects,
            supports=self._supports,
            object_body_names=self._object_body_names,
            object_body_groups=object_body_groups,
            joint_groups={
                group: [name for name in names if name not in program.pose_servos]
                for group, names in contract["joint_groups"].items()
            },
            body_iquat=control_model.body_iquat[object_body_ids],
            dof_armature=np.asarray(control_model.dof_armature, dtype=np.float64),
            dof_inertia=control_model.dof_M0,
            actuator_dof_ids=control_model.jnt_dofadr[self._scalar_joint_ids],
            object_body_extents=object_body_extents(control_model, object_body_ids),
            mode=cfg.mode,
            rng=np.random.default_rng(np.random.randint(0, 2**32)),
            playback_disturbance=cfg.playback_disturbance,
        )

    def _bind_reference(self, program):
        """Runtime tensors of the reference, checked once; the program itself stays on the CPU."""
        # Keep the serializable program on CPU and bind only runtime arrays.
        self._reference = SimpleNamespace(
            **{
                name: torch.as_tensor(value, device=self.device, dtype=torch.float32)
                for name in (
                    "robot_q",
                    "robot_dq",
                    "object_root_pose",
                    "object_root_twist",
                    "object_q",
                    "object_dq",
                    "action_scales",
                    "action_base_q",
                    "action_base_wrist_pose",
                    "wrist_reference",
                    "wrist_local_pose",
                )
                if (value := getattr(program, name)) is not None
            }
        )
        # Hand errors against the kinematic reference feed its terminations and rewards.
        self._hand_errors = program.hand_termination_active or bool(
            {"wrist_position_error", "wrist_orientation_error"}
            & program.reward_extensions.hand_errors
        )
        if self._wrist_velocity_rewarded:
            self._reference.wrist_twist = wrist_reference_twist(
                self._reference.wrist_reference, program.task_fps,
                demo_initial_velocity=program.demo_initial_velocity,
            )
        if program.fingertip_deviation_threshold_m is not None:
            self._reference.fingertip_position = torch.as_tensor(
                program.reference_body_positions(program.fingertip_bodies),
                device=self.device, dtype=torch.float32,
            )
        self._tracking = {
            name: SimpleNamespace(
                **{
                    key: torch.as_tensor(
                        getattr(part, key), device=self.device, dtype=torch.float32
                    )
                    for key in ("local_positions", "world_positions", "world_quaternions")
                }
            )
            for name, part in program.tracking_parts.items()
        }
        # Static data errors must fail once, never become recoverable physics failures.
        for group in (self._reference, *self._tracking.values()):
            for name, value in vars(group).items():
                if not torch.isfinite(value).all():
                    raise ValueError(f"reference {name} must be finite in the task dtype")
                if (name == "world_quaternions" or name.endswith("pose")
                        or name == "wrist_reference"):
                    quat = (value if name == "world_quaternions"
                            else value.reshape(-1, 7)[:, 3:])
                    norm = quat.norm(dim=-1)
                    valid = torch.isfinite(norm) & (norm > torch.finfo(value.dtype).eps)
                    if not valid.all():
                        raise ValueError(f"reference {name} must contain valid quaternions")

    def _bind_target_history(self, program):
        """The previous joint targets and, if a term needs it, their acceleration history."""
        num_envs, layout, contract = self.num_envs, self._layout, program.observation_contract
        self._previous_joint_target = torch.zeros((num_envs, layout.nq), device=self.device)
        self._previous_action_base = torch.zeros_like(self._previous_joint_target)
        self._previous_clipped_residual = torch.zeros((num_envs, layout.nv), device=self.device)
        self._joint_target_history = None
        if "joint_target_scales" in contract:
            self._joint_target_history = JointTargetHistory(
                num_envs,
                torch.as_tensor(
                    contract["joint_target_scales"], device=self.device, dtype=torch.float32
                ),
                1.0 / program.task_fps,
                layout,
                accelerations=tuple(program.reward_extensions.joint_target_acceleration),
            )
            # Tangent dofs: a pose joint's first three are translation, the rest rotation.
            kinds = [
                kind for unit in program.robot_joint_units
                for kind in (["m"] * 3 + ["rad"] * 3 if unit == POSE_UNIT else [unit])
            ]
            wrist_dofs = layout.v_indices(self._joint_groups["wrist"])
            self._acceleration_groups = {
                "wrist_translation": [i for i in wrist_dofs if kinds[i] == "m"],
                "wrist_rotation": [i for i in wrist_dofs if kinds[i] == "rad"],
                "hand": layout.v_indices(self._joint_groups["hand"]),
            }
            self._acceleration_group_indices = {
                name: torch.as_tensor(columns, dtype=torch.long, device=self.device)
                for name, columns in self._acceleration_groups.items()
            }

    def _bind_object_wrenches(self, cfg, backend, program, control_model):
        """The wrenches on the objects: assistance and disturbance."""
        scene_names = self._scene_names
        object_body_ids = [scene_names.body_id(name) for name in self._object_body_names]
        voc_curriculum = cfg.voc_curriculum if self._collect_training_episodes else None
        self._recovery = None
        self._recovery_wrench = self._disturbance_wrench = self._object_wrench = None
        if self._recovery_steps or self._voc_schedule is not None:
            from leanretarget.physics_retarget.tracking.terms.object_recovery import ObjectRecovery

            # The curriculum owns the gains; its reset hold copies them into reset_stabilization.
            self._recovery = ObjectRecovery(
                voc_curriculum if voc_curriculum is not None else cfg.reset_stabilization,
                self._randomization,
                [scene_names.body_id(name) for name in program.object_root_bodies],
                object_body_ids, control_model, program,
            )
            recovery_bodies = [scene_names.body_name(int(body)) for body in self._recovery.body_ids]
            recovery_names = sorted(
                {*recovery_bodies, *self._force_body_names}, key=scene_names.body_id,
            )
            self._recovery_part_columns = torch.as_tensor(
                [recovery_names.index(name) for name in recovery_bodies],
                device=self.device, dtype=torch.long,
            )
            self._recovery_force_columns = torch.as_tensor(
                [recovery_names.index(name) for name in self._force_body_names],
                device=self.device, dtype=torch.long,
            )
            self._recovery_wrench = BodyWrench(
                backend, self._objects, recovery_names, device=self.device, torque=True,
                term_name="reset_stabilization",
            )
        if self._randomization.disturbance_terms:
            from unisim.dr.interval import INTERVAL_TERM_BODY_TORQUE

            self._disturbance_wrench = BodyWrench(
                backend, self._objects, self._force_body_names, device=self.device,
                torque=INTERVAL_TERM_BODY_TORQUE in self._randomization.disturbance_terms,
                term_name="object_force",
            )

    def _bind_reader(self, backend, program, control_model):
        """The packed state reader and the contact rewards that read from it."""
        layout = self._layout
        robot_columns = None
        if layout.has_pose:
            qpos_columns, qvel_columns = model_columns(control_model, program.robot_joint_names)
            robot_columns = (qpos_columns, qvel_columns, control_model.qpos0[qpos_columns])
        self._reader = TaskStateReader(
            backend, self.scene, self._robot, self._objects,
            (*tracking_body_names(program), *self._object_body_names),
            (
                *(name for group in program.table_sensor_names for name in group),
                *(binding.name for binding in self._contact_bindings),
                *self._control_diagnostics.sensor_names,
                *(name for group in program.object_support_sensor_names for name in group),
            ),
            device=self.device,
            robot_columns=robot_columns,
            velocity_bodies=(
                program.wrist_body_names if self._wrist_velocity_rewarded else ()
            ),
        )
        if program.reward_extensions.contact_active:
            self._contact_scores = ContactScores(
                self._reader, program, self._contact_bindings, self.num_envs,
            )
        if program.reward_extensions.contact_flashchord_active:
            from unisim.capabilities import SupportLevel

            from leanretarget.physics_retarget.tracking.terms.flashchord_contact import (
                FlashChordContactObjective,
            )

            views = backend.get_capabilities().get("tensor.batched_body_pair_contacts")
            if views is None or views.support is not SupportLevel.EXACT:
                raise ValueError(
                    "the FlashCHORD contact reward requires batched body-pair contact views, "
                    f"which backend {backend.backend_type!r} does not provide"
                )
            self._flashchord_contact = FlashChordContactObjective(
                program.flashchord_contact,
                program.reward_extensions.contact_flashchord,
                backend,
                self._reader,
                self.num_envs,
                self.device,
            )

    def _require_masked_reset(self) -> None:
        """Fail closed when the built task disagrees with ``masked_reset_supported``."""
        supported = (
            self._step_graph_supported()
            and not self._roll_in
            and self._guided_starts is None
            and self._randomization.masked_reset_supported
            and (
                self._return_sampler is not None
                or not self._program.lifecycle["rsi"]["enabled"]
                or self._cfg.mode == "playback_final"
            )
        )
        if not supported:
            raise RuntimeError(
                "masked_reset_supported accepted a task whose reset needs row indices"
            )

    def _step_graph_supported(self) -> bool:
        """Fixed-shape capture needs a CUDA task without host-driven step features."""
        extensions = self._program.reward_extensions
        return (
            self.device.type == "cuda"
            and self._recovery is None
            and self._action_lag is None
            and not self._randomization.pulse_terms
            and not (self._has_contact_sensors and self._program.contact_sensor_extra_forward)
            and not extensions.contact_active
            and not extensions.contact_flashchord_active
        )

    def _use_step_graph(self) -> bool:
        return (
            self._step_graph is not None
            and self._video_capture is None
        )

    def _configure_pose_servos(self, backend, program):
        """Drive each pose joint's free body with UniSim's floating-root servo, as h2r does."""
        from unisim.backend.base import TensorExecution
        from unisim.backend.floating_root_servo import FloatingRootServoConfig

        if not backend.get_tensor_capabilities().floating_root_servo:
            raise NotImplementedError(
                f"{backend.backend_type} has no floating-root servo for the robot's pose joints"
            )
        for name in (*pose_joints(program), *parked_pose_joints(program)):
            servo = program.pose_servos[name]
            backend.configure_floating_root_servo(FloatingRootServoConfig(
                body_name=str(servo["body"]),
                kp_t=float(servo["kp_translation"]), kd_t=float(servo["kd_translation"]),
                kp_r=float(servo["kp_rotation"]), kd_r=float(servo["kd_rotation"]),
            ))
        # Device-resident backends take device targets; the host backend takes NumPy.
        self._servo_device_targets = (
            backend.get_tensor_capabilities().execution is TensorExecution.DEVICE_RESIDENT
        )

    def _command_pose_servos(self, targets):
        """Hand each pose joint's world pose target (q-layout columns) to its servo."""
        poses = targets[:, self._layout.pose_q]
        commands = [
            (body, poses[:, index].to(torch.float32).contiguous())
            for index, body in enumerate(self._pose_servo_bodies)
        ]
        for body, pose in (*commands, *self._parked_servo_targets):
            if self._servo_device_targets:
                self.backend.set_floating_root_servo_target_tensor(body, pose)
            else:
                self.backend.set_floating_root_servo_target(body, pose.detach().cpu().numpy())

    def _configure_parked(self, program, control_model, active_actuators):
        """Hold a hand the task does not use at its parking pose: constant actuator and servo
        targets, and its reset state. It takes no action and no observation or reward term."""
        self._active_actuators = torch.as_tensor(active_actuators, device=self.device)
        self._parked_actuators = None
        self._parked_servo_targets = ()
        self._parked = None
        if not program.parked_joint_names:
            return
        from leanretarget.contracts.reference import joint_columns

        columns = dict(zip(
            program.parked_joint_names, joint_columns(program.parked_joint_units)[0], strict=True,
        ))
        q = program.parked_q

        def values(names):
            return torch.as_tensor(
                np.concatenate([q[columns[name]] for name in names]) if names else np.zeros(0),
                dtype=torch.float32, device=self.device,
            )

        scalar = parked_scalar_joints(program)
        self._parked_actuators = torch.as_tensor(
            actuator_indices(control_model, scalar), device=self.device,
        )
        self._parked_ctrl = values(scalar)
        poses = parked_pose_joints(program)
        self._parked_servo_targets = tuple(
            (str(program.pose_servos[name]["body"]),
             values((name,)).expand(self.num_envs, 7).contiguous())
            for name in poses
        )
        self._parked = SimpleNamespace(
            entity=self.scene[PARKED], q=self._parked_ctrl,
            root=torch.cat((values(poses[:1]), torch.zeros(6, device=self.device))),
        )

    def _write_joint_targets(self, targets):
        """Send q-layout joint targets: scalar joints to actuators, pose joints to servos."""
        scalar = targets[:, self._layout.scalar_q] if self._layout.has_pose else targets
        if self._parked_actuators is None:
            self._control.copy_(scalar)
        else:
            self._control[:, self._active_actuators] = scalar.to(self._control.dtype)
            self._control[:, self._parked_actuators] = self._parked_ctrl
        # UniSim's servo target setter reads the device (it rejects a zero quaternion), which a
        # capture cannot: under the step graph it runs after the action segment.
        if (self._layout.has_pose or self._parked_servo_targets) and not self._use_step_graph():
            self._command_pose_servos(targets)

    @property
    def action_space(self) -> gym.spaces.Box:
        """Return normalized residual actions in named actuator order.

        Args:
            None.

        Returns:
            Fixed-width normalized action box.
        """
        width = len(self._program.action_names)
        return gym.spaces.Box(-1.0, 1.0, shape=(width,), dtype=np.float64)

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        """Return fixed actor and privileged critic observation groups.

        Args:
            None.

        Returns:
            Actor and critic observation widths.
        """
        return {
            name: group["width"]
            for name, group in self._program.observation_contract["layout"].items()
        }

    def _initial_episode_steps(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

    def _graph_generators(self) -> list[torch.Generator]:
        generators = [*super()._graph_generators(), self._rng]
        disturbance = getattr(self._randomization, "_disturbance_rng", None)
        if disturbance is not None:
            generators.append(disturbance)
        # The masked reset draws from these inside its captured segment.
        if self._lifecycle_generator is not None:
            generators.append(self._lifecycle_generator)
        if self._return_sampler is not None:
            generators.append(self._return_sampler.generator)
        return [generator for generator in generators if generator.device.type == "cuda"]

    def _unassisted_steps(self, steps):
        """Horizon and success windows start after each environment's assistance."""
        return (steps - self._recovery_lengths).clamp_min(0) if self._recovery_steps else steps

    def _reference_steps(self, steps):
        """Only frozen recovery pauses reference progress; roll-in advances normally."""
        if self._roll_in:
            return steps
        return (steps - self._recovery_lengths).clamp_min(0) if self._recovery_steps else steps

    def _recovery_active(self, steps):
        return steps < self._recovery_lengths

    def _voc_row_scale(self, steps):
        """Assistance of the control step taken from episode step ``steps``.

        Holds and stabilization assist fully; afterwards training rows follow the
        curriculum. Validation rows are never assisted by the curriculum.
        """
        recovering = self._recovery_active(steps)
        if self._voc_schedule is None:
            return recovering.float()
        return torch.where(
            recovering, 1.0, torch.where(self._training_episodes, self._voc_scale, 0.0),
        )

    def set_voc_iteration(self, iteration: int) -> None:
        """Select the curriculum scale for a learner iteration; -1 during replay warmup."""
        from leanretarget.physics_retarget.tracking.terms.object_recovery import (
            voc_schedule_scale,
        )

        stage, scale = voc_schedule_scale(self._voc_schedule, iteration)
        if stage != self._voc_stage:
            self._voc_stage, self._voc_target = stage, scale
            self._voc_scale.fill_(scale)

    def init_state(self) -> TorchEnvState:
        """Distinguish each explicit full reset from terminal autoresets."""
        self._censor_full_sequence_episodes()
        self._initial_reset_pending = True
        return super().init_state()

    def reset(self, env_ids=None, *, seed=None):
        """Reset selected environment rows through UniLab's reset lifecycle.

        UniLab owns the transaction: reset events, the reset owner's staged
        state, the commit and the reset observations. The task adds its sampler
        bookkeeping and the numerics check of the committed rows.

        ``env_ids`` is int64 environment ids, or UniLab's fixed-shape
        ``ResetSelection`` for the masked autoreset. The selection form is the
        autoreset of done rows: fixed shapes and no host read, so UniLab can
        capture the whole reset as one CUDA graph.
        """
        if is_reset_selection(env_ids):
            # Task reads inside the lifecycle must see the committed state, not
            # this step's packet.
            self._reader.invalidate()
            self._observation_cache = None
            obs, _ = super().reset(env_ids, seed=seed)
            self._check_reset_numerics(env_ids, obs)
            return obs, {"reference_index": self._state.info["reference_index"]}
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if (
            not isinstance(env_ids, torch.Tensor)
            or env_ids.dtype != torch.int64
            or env_ids.ndim != 1
            or env_ids.device != self.device
        ):
            raise ValueError("reset requires int64 environment IDs on the environment device")
        ids = env_ids
        if self._return_sampler is not None and (
            not self._autoreset_reset_active or self._initial_reset_pending
        ):
            # A manual or full reset ends these envs' pending return sequences.
            self._return_sampler.split(ids)
        if not self._autoreset_reset_active:
            self._censor_full_sequence_episodes(ids)
        if not len(ids):
            return self._state.obs, {}
        # Task reads inside the lifecycle must see the committed state, not this
        # step's packet.
        self._reader.invalidate()
        self._observation_cache = None
        obs, _ = super().reset(ids, seed=seed)
        if not self._autoreset_reset_active or self._initial_reset_pending:
            self._state.terminated[ids] = False
            self._state.truncated[ids] = False
            self._state.reward[ids] = 0.0
        self._initial_reset_pending = False
        self._check_reset_numerics(ids, obs)
        if not self._autoreset_reset_active:
            self._clear_step_final_observation()
        return obs, {"reference_index": self._state.info["reference_index"]}

    def _check_reset_numerics(self, ids, observation=None):
        numerics = NumericalStep(self.num_envs, self.device)
        if is_reset_selection(ids):
            for name, value in (observation or {}).items():
                numerics.check(name, value)
            numerics.bad.logical_and_(ids.mask)
            # A captured reset cannot raise on a device verdict. The env
            # publishes it with its other fail-closed checks at the next poll.
            self._reset_numerics = numerics
            self.require(
                torch.logical_not(numerics.bad.any()),
                "reset.numerics",
                "masked reset produced invalid reset observations",
            )
            return
        values = None
        if observation is None:
            values = self._reader.read()
            check_physics(numerics, values)
        for name, value in (observation or {}).items():
            numerics.check(name, value)
        selected = torch.zeros_like(numerics.bad)
        selected[ids] = True
        numerics.bad &= selected
        if numerics.bad.any():
            # The physics packet is only needed by the failure dump; a valid reset
            # does not pay for the read.
            values = self._reader.read() if values is None else values
            self._reset_nonfinite_count += int(numerics.bad.sum())
            self._state.info.setdefault("log", {})["Numerics/reset_nonfinite_count"] = (
                self._reset_nonfinite_count
            )
            self._dump_numerical_failure(numerics, values, reset=True)
            raise RuntimeError(
                "indexed reset produced invalid physics/observations for environments "
                f"{numerics.bad.nonzero().flatten().tolist()}"
            )

    def _dump_numerical_failure(self, numerics, values, *, reset=False):
        # Bound disk/host work to the first transition failure and fatal reset failure.
        if self._numerical_dumped and not reset:
            return
        ids = numerics.bad.nonzero().flatten()[:4]

        def selected(value):
            return value[ids].detach().cpu().clone()

        dr = self._randomization
        payload = {
            "step": self.step_counter, "reset": reset, "env_ids": ids.cpu(),
            "reset_nonfinite_count": self._reset_nonfinite_count,
            "fields": {name: selected(mask) for name, mask in numerics.field_masks().items()},
            "physics": {name: selected(value) for name, value in values.items()},
            "reference_start": selected(self._reference_start_indices),
            "episode_steps": selected(self._state.info["steps"]),
            "action": selected(self._observation_buffer.last_action),
            "dr": {
                name: (selected(value) if isinstance(value, torch.Tensor)
                       else np.asarray(value)[ids.cpu().numpy()].copy())
                for name in ("_wrench", "_next_force", "_force_until")
                if (value := getattr(dr, name, None)) is not None
            },
        }
        directory = Path(self._cfg.numerical_failure_dir or "numerical_failures")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{os.getpid()}-step-{self.step_counter}-reset-{int(reset)}.pt"
        torch.save(payload, path)
        logging.getLogger(__name__).warning("Numerical failure saved to %s", path)
        self._numerical_dumped = True

    def poll_finite_validation(self, *, force: bool = False) -> bool:
        if not self.masked_autoreset:
            return super().poll_finite_validation(force=force)
        try:
            return super().poll_finite_validation(force=force)
        except ValueError:
            # The masked reset publishes its numerics verdict through this poll.
            # Keep the row-indexed path's count and failure dump before the raise.
            numerics = self._reset_numerics
            if numerics is not None and bool(numerics.bad.any()):
                self._reset_nonfinite_count += int(numerics.bad.sum())
                self._state.info.setdefault("log", {})["Numerics/reset_nonfinite_count"] = (
                    self._reset_nonfinite_count
                )
                self._dump_numerical_failure(numerics, self._reader.read(), reset=True)
            raise

    def _run_masked_autoreset(self) -> None:
        """Run UniLab's fixed-shape autoreset and keep this task's episode bookkeeping.

        UniLab's masked lifecycle replaces ``_reset_done_envs``, so the outcome
        counts of the ended episodes are reduced here instead. On the captured
        path the update segment already stored them in its scalar sink, which is
        read with the step's other scalars: nothing here waits for the device.
        """
        captured = (
            self._use_step_graph() and self._step_graph is not None
            and self._step_graph.update.captured
        )
        if not captured:
            # Observers or video capture replaced the step graphs, or the update
            # graph is still warming up: UniLab's body runs eagerly.
            counts = (
                self._reset_outcome_counts(self._state, pending=False)
                if self._collect_training_episodes else None
            )
            self._masked_reset_ids = (self._state.terminated | self._state.truncated).nonzero(
            ).flatten()
            self._masked_autoreset_body()
            if counts is not None:
                self._episode_log.record(counts.tolist())
            return
        super()._run_masked_autoreset()
        if self._collect_training_episodes:
            self._episode_log.record(self._step_graph.outcome_counts)

    def _reset_outcome_counts(self, state, *, pending: bool) -> torch.Tensor:
        """``count_outcomes`` of this step's reset rows.

        ``pending`` reads ``state`` as the update segment left it, before UniLab advances the
        episode counters.
        """
        steps = state.info["steps"] + 1 if pending else state.info["steps"]
        return count_outcomes(
            state.info["tracking_reward"]["termination"],
            done=state.terminated | state.truncated,
            training=self._training_episodes, full_sequence=self._full_sequence_episodes,
            failed=self._tracking_failed, steps=steps,
            unassisted_steps=self._unassisted_steps(steps),
            horizon=self._cfg.collector_horizon_steps,
            control_steps=self._program.frame_count - 1,
        )

    def _compute_truncated(self, state):
        steps = self._unassisted_steps(state.info["steps"])
        truncated = steps >= self._program.max_episode_steps
        horizon = self._cfg.collector_horizon_steps
        if self._collect_training_episodes and horizon is not None:
            local = self._training_episodes & ~self._full_sequence_episodes
            truncated = truncated | ((steps >= horizon) & local)
        return truncated & ~state.terminated

    def _reset_done_envs(self, *, done_active: bool = False) -> None:
        """Record the outcomes of the ended episodes, then reset them."""
        # UniLab also enters here from init_state with synthetic done flags.
        if self._initial_reset_pending or not self._collect_training_episodes:
            super()._reset_done_envs(done_active=done_active)
            return
        state = self._state
        assert state is not None
        done = state.terminated | state.truncated
        steps = state.info["steps"]
        unassisted = self._unassisted_steps(steps)
        demo_end = state.info["tracking_reward"]["termination"]["demo_end"]
        counts = self._reset_outcome_counts(state, pending=False).tolist()
        if self._episode_log.record(counts):
            self._full_sequence_episodes[done] = False
        if self._roll_in:
            success = demo_end
            if self._cfg.collector_horizon_steps is not None:
                success = demo_end | (unassisted >= self._cfg.collector_horizon_steps)
            self._episode_log.record_roll_in(
                ended=done & self._training_episodes & (steps > 0),
                reached=self._roll_in_reached, success=success & ~self._tracking_failed,
                failed=self._tracking_failed,
            )
        if self._guided_starts is not None:
            # Update the sampled target before the reset draws the next batch.
            self._guided_starts.record_ended(
                done=done, truncated=state.truncated, demo_end=demo_end,
                failed=self._tracking_failed, steps=steps, unassisted_steps=unassisted,
            )
        super()._reset_done_envs(done_active=done_active)

    def supermimic_sampling_snapshot(self):
        """Read-only V, counts, focus, effort and q; None without the recipe."""
        if self._return_sampler is None:
            return None
        return self._return_sampler.snapshot()

    def pop_segment_diagnostics(self):
        return self._guided_starts.diagnostics.pop(self._guided_starts.sampler)

    def _censor_full_sequence_episodes(self, ids=slice(None)):
        if self._full_sequence_probability:
            self._episode_log.censor_full(
                int(torch.count_nonzero(self._full_sequence_episodes[ids]))
            )
            self._full_sequence_episodes[ids] = False

    def finalize_full_sequence_stats(self) -> dict[str, int]:
        """Censor remaining full episodes exactly once, before collector teardown."""
        self._censor_full_sequence_episodes()
        return dict(self._episode_log.full_totals)

    def pop_episode_log(self) -> dict[str, float | int]:
        """Return rollout event counts and weighted rates, then start a new window."""
        full = bool(self._full_sequence_probability)
        if full and self._mixture_reset_counts is not None:
            # The masked reset sums the two reset counts on the device.
            for name, count in zip(
                ("full_reset", "recipe_reset"), self._mixture_reset_counts.tolist(), strict=True,
            ):
                self._episode_log.mixture[name] += count
            self._mixture_reset_counts.zero_()
        result = self._episode_log.pop(
            full_active=int(torch.count_nonzero(self._full_sequence_episodes)) if full else None,
            roll_in=self._roll_in,
        )
        for sampler_log in (
            self._guided_starts and self._guided_starts.pop_log,
            self._return_sampler and self._return_sampler.log,
        ):
            if sampler_log is not None:
                result.update(sampler_log(self._full_sequence_probability or 0.0))
        return result

    def step(self, actions: torch.Tensor) -> TorchEnvState:
        """Step, then publish the transition and completed windows to the start sampler."""
        if self._full_sequence_probability:
            if self._state is None:
                self.init_state()
            # One host read for both counts.
            full, training = torch.stack(
                (self._full_sequence_episodes, self._training_episodes)
            ).count_nonzero(dim=1).tolist()
            full, training = int(full), int(training)
            recipe = training - full
            self._episode_log.mixture["full_transition"] += full
            self._episode_log.mixture["recipe_transition"] += recipe
        guided = self._guided_starts
        if guided is not None:
            guided.skipped_truncations = 0
        state = super().step(actions)
        self._record_return_transition(state)
        if guided is not None:
            guided.record_reached_horizon(
                ended=state.terminated | state.truncated, failed=self._tracking_failed,
                unassisted_steps=self._unassisted_steps(state.info["steps"]),
            )
            state.info["log"]["Sampling/skipped_truncations_per_vector_step"] = (
                guided.skipped_truncations
            )
        return state

    def _step_physics(self, ctrl):
        """Step one control period; an observer sees the state after every physics step."""
        if self.physics_step_observer is None:
            return super()._step_physics(ctrl)
        if self._recovery is not None or self._randomization.pulse_terms:
            raise RuntimeError("physics steps are observed only without pulses and assistance")
        for substep in range(self._cfg.sim_substeps):
            if substep and self._disturbance_wrench is not None:
                # The backend holds a staged wrench for one call, not for the control period.
                self._disturbance_wrench.apply(self._object_wrench)
            result = self.backend.step_tensor(ctrl, 1)
            self.physics_step_observer(self)
        return result

    def _capture_return_frames(self, indices, steps):
        """Before physics: autoreset can overwrite reference_index and ownership."""
        if self._return_sampler is None:
            return
        # Validation, playback and other non-training rows are not owned.
        valid = self._training_episodes.clone()
        if self._recovery_steps:
            valid &= ~self._recovery_active(steps)
        self._return_pending = (indices.clone(), valid)

    def _capture_return_facts(self, state, bad):
        """Terminal facts of the completed transition, before autoreset can replace them."""
        if self._return_sampler is None:
            return
        self._return_facts = (
            state.reward.clone(), self._tracking_failed.clone(),
            state.info["tracking_reward"]["termination"]["demo_end"].clone(), bad.clone(),
        )

    def _record_return_transition(self, state):
        """After this step's autoresets, matching the official runner's publication."""
        if self._return_sampler is None or self._return_pending is None:
            return
        frames, valid = self._return_pending
        reward, failed, demo_end, bad = self._return_facts
        # Truncation (timeout or local cutoff) is not cleared by autoreset.
        self._return_sampler.record(
            frames, reward, failed, demo_end, state.truncated, valid & ~bad,
        )
        self._return_pending = self._return_facts = None

    def _sample_recipe_starts(self, ids):
        """Draw only the episodes assigned to the selected reset recipe."""
        if is_reset_selection(ids):
            # Device-side draw for every row: the selection keeps its rows.
            if self._return_sampler is None:
                raise NotImplementedError("this start sampler needs row-indexed resets")
            return self._return_sampler.sample(self.num_envs)
        count = len(ids)
        if self._return_sampler is not None:
            return self._return_sampler.sample(count).cpu().numpy()
        if not self._lifecycle["rsi"]["enabled"] or self._cfg.mode == "playback_final":
            return np.zeros(count, dtype=np.intp)
        sampler = self._start_sampler if self._guided_starts is None else (
            self._guided_starts.sampler
        )
        return sampler.sample(count)[0]

    def _sample_reset_frames(self, ids):
        """Choose target frames and record which sampler owns each episode."""
        if is_reset_selection(ids):
            return self._sample_reset_frames_masked(ids)
        self._training_episodes[ids] = (
            self._collect_training_episodes and self._validation_reference_start is None
        )
        # Persist participation at reset: validation clears its override
        # immediately afterward, before this episode finishes.
        self._full_sequence_episodes[ids] = False
        if self._validation_reference_start is None:
            if self._full_sequence_probability:
                full = self._lifecycle_rng.random(len(ids)) < self._full_sequence_probability
                self._full_sequence_episodes[ids] = torch.as_tensor(full, device=self.device)
                starts = np.zeros(len(ids), dtype=np.int64)
                if not full.all():
                    recipe_ids = ids[torch.as_tensor(~full, device=self.device)]
                    starts[~full] = self._sample_recipe_starts(recipe_ids)
                self._episode_log.mixture["full_reset"] += int(full.sum())
                self._episode_log.mixture["recipe_reset"] += int((~full).sum())
            else:
                starts = self._sample_recipe_starts(ids)
        else:
            starts = np.full(len(ids), self._validation_reference_start, dtype=np.int64)
        starts = torch.as_tensor(starts, dtype=torch.int64, device=self.device)
        if self._guided_starts is not None:
            self._guided_starts.assign(
                ids, starts,
                (self._validation_reference_start is None) & ~self._full_sequence_episodes[ids],
            )
        if torch.any(starts >= self._program.frame_count - 1):
            raise ValueError("RSI start must have a following control interval")
        self._target_start_indices[ids] = starts
        return starts

    def _sample_reset_frames_masked(self, selection):
        """``_sample_reset_frames`` for UniLab's fixed-shape reset selection.

        Every row draws on the device and the selection keeps its rows, so the
        shapes never depend on the number of reset rows and nothing is read on
        the host. Mixture counts of the selected rows are summed on the device
        and read when the episode log is published.
        """
        mask = selection.mask
        training = self._collect_training_episodes and self._validation_reference_start is None
        merge_rows_(self._training_episodes, selection, training)
        merge_rows_(self._full_sequence_episodes, selection, False)
        if self._validation_reference_start is None:
            if self._full_sequence_probability:
                full = torch.rand(
                    self.num_envs, device=self.device, generator=self._lifecycle_generator,
                ) < self._full_sequence_probability
                merge_rows_(self._full_sequence_episodes, selection, full)
                starts = torch.where(full, 0, self._sample_recipe_starts(selection))
                self._mixture_reset_counts[0] += (mask & full).sum()
                self._mixture_reset_counts[1] += (mask & ~full).sum()
            else:
                starts = self._sample_recipe_starts(selection)
        else:
            starts = torch.full(
                (self.num_envs,), self._validation_reference_start,
                dtype=torch.int64, device=self.device,
            )
        # A captured reset cannot raise here; the env publishes this verdict at its poll.
        self.require(
            (starts < self._program.frame_count - 1).all(), "reset.start",
            "RSI start must have a following control interval",
        )
        merge_rows_(self._target_start_indices, selection, starts)
        return starts

    def _build_reset_plan(
        self, env_indices: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict]:
        """Build one independent reference state without touching the backend.

        Args:
            env_indices: Selected vectorized environment indices, or UniLab's
                fixed-shape ``ResetSelection`` (every row is then built and the
                selection keeps its rows).

        Returns:
            The task state of the selected rows (``robot_q``, ``robot_dq``,
            ``object_q``, ``object_dq``, ``object_root_pose``,
            ``object_root_twist``) and their reset info.
        """
        selection = is_reset_selection(env_indices)
        if selection:
            ids = env_indices
        else:
            ids = torch.as_tensor(env_indices, device=self.device, dtype=torch.int64)
            if ids.ndim != 1 or torch.any(ids < 0) or torch.any(ids >= self.num_envs):
                raise ValueError("reset env_indices must be valid environment ids")
        starts = self._sample_reset_frames(ids)
        if self._roll_in:
            self._recovery_lengths[ids] = starts.clamp_max(self._recovery_steps)
            starts = starts - self._recovery_lengths[ids]
            self._roll_in_reached[ids] = self._recovery_lengths[ids] == 0
        merge_rows_(self._reference_start_indices, ids, starts)
        training = self._validation_reference_start is None
        if self._guided_starts is not None and training:
            self._guided_starts.count_resets(starts)
        reference = self._reference_state(starts)
        noisy = self._reference_noise and training
        if noisy:
            self._add_reference_noise(reference)
        if self._finger_openness is not None and training:
            lengths = self._recovery_lengths if selection else self._recovery_lengths[ids]
            self._open_held_fingers(reference, lengths > 0)
        state = {
            name: reference[name]
            for name in ("robot_q", "robot_dq", "object_q", "object_dq", "object_root_pose")
        }
        # World-frame origin twist, as UniLab's root-state contract takes it.
        state["object_root_twist"] = self._reference_object_twist(starts)
        if self._recovery_steps and not self._roll_in:
            # A frozen pose has zero target velocity, including RSI in mid-motion.
            for name in ("robot_dq", "object_dq", "object_root_twist"):
                state[name] = torch.zeros_like(state[name])
        return state, {"reference_index": starts, "reference_noise": noisy}

    def _stage_reset_state(self, env_ids, state) -> None:
        """Stage the selected rows' state through UniLab's mask reset transaction.

        UniLab takes full-width tables and merges the masked rows. A ``ResetSelection`` brings
        them; its checks are deferred verdicts, so a captured reset reads nothing on the host.
        """
        layout = self._layout
        selection = is_reset_selection(env_ids)
        if selection:
            mask = env_ids.mask
        else:
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[env_ids] = True

        def table(value, unit=()):
            if selection:
                return value.contiguous()
            # UniLab validates every row, so those outside the mask must stay finite, with
            # unit quaternions through the ``unit`` column.
            full = torch.zeros((self.num_envs, *value.shape[1:]), device=self.device)
            full[..., unit] = 1.0
            full[env_ids] = value
            return full

        count = len(state["robot_q"])
        roots = []
        robot_q, robot_dq = state["robot_q"], state["robot_dq"]
        if layout.has_pose:
            pose, twist = robot_q[:, layout.pose_q], robot_dq[:, layout.pose_v]
            # A root state takes the world angular velocity; qvel holds it in the body frame.
            angular = rotate_vectors_wxyz(pose[..., 3:], twist[..., 3:])
            wrists = torch.cat((pose, twist[..., :3], angular), dim=-1)
            roots += [(entity, wrists[:, i]) for i, entity in enumerate(self._pose_entities)]
            robot_q, robot_dq = robot_q[:, layout.scalar_q], robot_dq[:, layout.scalar_v]
        self._robot.write_joint_state_to_sim_mask(table(robot_q), table(robot_dq), mask)
        if self._parked is not None:
            # The parked hand restarts at rest on its parking pose.
            parked = self._parked
            if parked.q.numel():
                held = table(parked.q.expand(count, -1))
                parked.entity.write_joint_state_to_sim_mask(held, torch.zeros_like(held), mask)
            roots.append((parked.entity, parked.root.expand(count, -1)))
        poses = state["object_root_pose"].reshape(count, -1, 7)
        twists = state["object_root_twist"].reshape(count, -1, 6)
        column = 0
        for index, entity in enumerate(self._objects):
            width = len(entity.joint_names)
            if width:
                columns = slice(column, column + width)
                entity.write_joint_state_to_sim_mask(
                    table(state["object_q"][:, columns]), table(state["object_dq"][:, columns]),
                    mask,
                )
            column += width
            roots.append((entity, torch.cat((poses[:, index], twists[:, index]), dim=-1)))
        roots = [
            (entity, table(root_state, unit=(6,)).contiguous()) for entity, root_state in roots
        ]
        if selection:
            for _, root_state in roots:
                self.require(
                    root_state_valid(root_state), "reset.root_state",
                    "masked reset root state must be finite with unit quaternions",
                )
        for entity, root_state in roots:
            entity.write_root_state_tensor_to_sim(root_state, mask)

    def _enter_reset_phase(self, env_indices: torch.Tensor) -> None:
        """Refresh local reset buffers and publish the reset-phase observation context.

        One physics snapshot serves both: the values do not change between the
        buffer reset and the observation build of the same reset.

        ``env_indices`` is environment ids or UniLab's fixed-shape
        ``ResetSelection``.
        """
        selection = is_reset_selection(env_indices)
        ids = env_indices if selection else torch.as_tensor(
            env_indices, device=self.device, dtype=torch.int64,
        )
        steps = self._state.info["steps"]
        indices = reference_indices(
            self._reference_steps(steps), self._program.frame_count,
            self._reference_start_indices,
        )
        snapshot = self._snapshot(indices)
        # A captured reset cannot raise on a device read: its numerics verdict
        # covers the selected rows.
        self._observation_buffer.reset(ids, check=not selection, **snapshot)
        self._observation_context = {
            "phase": "reset",
            "indices": indices,
            "snapshot": snapshot,
            "episode_steps": steps,
            "facts": None,
            "buffer_updated": True,
        }

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        if self._use_step_graph():
            return self._step_graph.apply_action(actions, state)
        self._scalar_sink = None
        self._action_reference_indices = reference_indices(
            self._reference_steps(state.info["steps"]),
            self._program.frame_count,
            self._reference_start_indices,
        )
        self._capture_return_frames(self._action_reference_indices, state.info["steps"])
        self._action_state = state
        self.event_manager.apply(mode="step", dt=self.step_dt)
        self.action_manager.process_public_action(actions)
        self.action_manager.apply_action()
        return self._control

    def _sample_object_wrench(self):
        """This control step's force pulses and held disturbance on the object roots."""
        randomization = self._randomization

        def body_pose():
            return self._reader.body_pose(self._object_body_names)

        pulses = randomization.interval_wrench(
            self.step_counter, body_pose, self._object_supported,
        )
        held = randomization.disturbance_wrench(body_pose)
        self._object_wrench = (
            pulses if held is None else held if pulses is None else pulses + held
        )
        return self._object_wrench

    def _apply_interval_wrench(self) -> None:
        if self._use_step_graph():
            return  # Submitted outside the captured segment; see TaskStepGraph.apply_action.
        indices = self._action_reference_indices
        state = self._action_state
        wrench = self._sample_object_wrench()
        if self._recovery is None:
            if wrench is not None:
                self._disturbance_wrench.apply(wrench)
            return
        values = self._reader.values
        recovering = self._recovery_active(state.info["steps"])
        # The curriculum and roll-in track the moving reference at frame k; frozen
        # stabilization and the reset hold track the stored reset pose at rest.
        moving = self._roll_in or self._voc_schedule is not None
        voc = self._recovery.wrench(
            values["object_root_pose"].reshape(self.num_envs, -1, 7),
            values["object_root_twist"].reshape(self.num_envs, -1, 6),
            self._reader.body_pose(self._object_body_names),
            values["object_dq"],
            self._voc_row_scale(state.info["steps"]),
            frames=indices,
            target_pose=self._reference.object_root_pose[indices] if moving else None,
            target_twist=self._reference_object_twist(indices) if moving else None,
            frozen=recovering if moving and not self._roll_in else None,
        )
        # Recovery and disturbance share one submission per receiving body.
        total = voc.new_zeros((self.num_envs, len(self._recovery_wrench.body_names), 6))
        total.index_add_(1, self._recovery_part_columns, voc)
        if wrench is not None:
            total.index_add_(1, self._recovery_force_columns, wrench)
        self._recovery_wrench.apply(total)

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        """Isolate bad physics rows before strict observation/reward helpers."""
        # One sampling decision for every contact consumer, including table
        # termination. Normal physics/reset forwards are independent of it.
        contact_timing = {"forward_ms": 0.0}
        if self._use_step_graph():
            return self._step_graph.update_state(state)
        self._scalar_sink = None
        # Physics advanced since the packet this env published last.
        self._reader.invalidate()
        if self._has_contact_sensors and self._program.contact_sensor_extra_forward:
            contact_timing = refresh_contact_sensors(self.backend)
            self._reader.invalidate()
        values = self._reader.read()
        numerics = NumericalStep(self.num_envs, self.device)
        check_physics(numerics, values)
        with self._reader.use_values(finite_physics(numerics, values, self._reader.fallback())):
            result = self._update_tracking_state(state, numerics, contact_timing)
        # The UniLab flag is read softly: the reset unit tests drive this method
        # on a task shell that has no ``TorchEnv`` base.
        if getattr(self, "persistent_step_buffers", False):
            # UniLab publishes the public copies after its masked reset, which
            # clears the termination manager's done buffers in place.
            result = result.replace(
                terminated=result.terminated.clone(), truncated=result.truncated.clone(),
            )
        self._numerical_transition_total += self.num_envs
        bad_count = int(numerics.bad.sum())
        self._numerical_bad_total += bad_count
        result.info["numerical_bad"] = numerics.bad.clone()
        result.info["log"].update({
            "Numerics/bad_env_count": bad_count,
            "Numerics/bad_transition_fraction": (
                self._numerical_bad_total / self._numerical_transition_total
            ),
            "Numerics/reset_nonfinite_count": self._reset_nonfinite_count,
        })
        if bad_count:
            self._dump_numerical_failure(numerics, values)
        self._capture_return_facts(result, numerics.bad)
        return result

    def _update_tracking_state(self, state, numerics, contact_timing):
        indices = reference_indices(
            self._reference_steps(state.info["steps"] + 1),
            self._program.frame_count,
            self._reference_start_indices,
        )
        if self._cfg.record_reference_steps:
            # Autoreset rewrites reference_index; preserve this reward target separately.
            state.info["transition_reference_step"] = indices.clone()
        snapshot = self._snapshot(indices)
        for name, value in snapshot.items():
            numerics.check(name, value, quaternion=name == "object_quat")
        snapshot = {
            name: numerics.replace(
                value, identity_quaternion(value) if name == "object_quat"
                else self._robot_q_rest if name == "robot_q" else 0.0,
            )
            for name, value in snapshot.items()
        }
        if self._scalar_sink is not None:
            # The captured observation builder cannot raise; defer the verdict.
            quat = snapshot["object_quat"]
            self._step_graph.verdict.require(
                torch.isfinite(quat).all()
                & (quat.norm(dim=-1) > torch.finfo(quat.dtype).eps).all(),
                "object quaternion must be finite and have nonzero norm",
            )
            if self._layout.has_pose:
                quat = snapshot["robot_q"][:, self._layout.pose_q[:, 3:]]
                self._step_graph.verdict.require(
                    torch.isfinite(quat).all()
                    & (quat.norm(dim=-1) > torch.finfo(quat.dtype).eps).all(),
                    "wrist pose quaternion must be finite and have nonzero norm",
                )
        # Reward, termination and critic terms share these tensors at reference frame k.
        facts = self._tracking_facts(indices, snapshot, numerics, state.info["steps"])
        point_residuals = facts["point_residuals"]
        weights = self._program.reward_scales
        linear_velocity_error = (
            facts["linear_velocity_error"] if weights["object_linear_velocity"] > 0 else None
        )
        angular_velocity_error = (
            facts["angular_velocity_error"] if weights["object_angular_velocity"] > 0 else None
        )
        self._tracking_step = {
            "state": state,
            "indices": indices,
            "snapshot": snapshot,
            "facts": facts,
            "numerics": numerics,
            "contact_timing": contact_timing,
        }
        self._observation_context = {
            "phase": "step",
            "indices": indices,
            "snapshot": snapshot,
            "episode_steps": state.info["steps"] + 1,
            "facts": facts,
            "buffer_updated": False,
        }
        self._observation_cache = None
        observation = self._map_observations(
            self.observation_manager.compute(update_history=True)
        )
        for name, value in observation.items():
            numerics.check(name, value)
        self.termination_manager.compute()
        masks = self._tracking_step["termination_masks"]
        contact_event_score = contact_distance_score = None
        if self._contact_scores is not None:
            contact_event_score, contact_distance_score = self._contact_scores(
                indices, numerics, contact_timing,
            )
        flashchord_terms = None
        flashchord_ms = 0.0
        if self._flashchord_contact is not None:
            flashchord_start = perf_counter()
            flashchord_terms = self._flashchord_contact(indices)
            flashchord_ms = (perf_counter() - flashchord_start) * 1000.0
        object_tracking_mask = None
        if (self._recovery_steps
                and self._cfg.reset_stabilization["disable_object_tracking_reward"]):
            # Use the executed interval's phase, including the last assisted step into T.
            object_tracking_mask = ~self._recovery_active(state.info["steps"])
        # Only what the enabled terms score; termination and logs read their errors from facts.
        extensions = self._program.reward_extensions
        reward_inputs = dict(
            keypoint_residuals=point_residuals if weights["object_keypoint"] > 0 else None,
            object_joint_error_rad=(
                facts["joint_error"] if extensions.object_joint_weight > 0 else None
            ),
            object_orientation_error_rad=(
                facts["object_orientation_error"]
                if extensions.object_orientation_weight > 0 else None
            ),
            object_linear_velocity_error=linear_velocity_error,
            object_angular_velocity_error=angular_velocity_error,
            **{name: facts[name] for name in sorted(extensions.hand_errors)},
            **{
                f"joint_target_acceleration_{name}": squared.mean(dim=1)
                for name, squared in (
                    self._joint_target_history.squared_accelerations.items()
                    if self._joint_target_history is not None else ()
                )
            },
            contact_event_score=contact_event_score,
            contact_distance_score=contact_distance_score,
        )
        if flashchord_terms is not None:
            reward_inputs.update(zip(FLASHCHORD_REWARD_INPUTS, flashchord_terms, strict=True))
        self._tracking_step["reward_inputs"] = reward_inputs
        self._tracking_step["object_tracking_mask"] = object_tracking_mask
        control_dt = 1.0 / self._program.task_fps
        step_reward = self.reward_manager.compute(dt=control_dt)
        reward = self._tracking_step["reward"]
        observation = {
            name: numerics.replace(value, state.obs[name])
            for name, value in observation.items()
        }
        self._tracking_step.pop("termination_masks", None)
        self.termination_manager.compute()
        masks = self._tracking_step["termination_masks"]
        failed = self.termination_manager.terminated & ~masks["demo_end"]
        self._tracking_failed[:] = failed
        if self._roll_in:
            self._roll_in_reached |= (
                (state.info["steps"] + 1 == self._recovery_lengths) & ~failed
            )
        if self._guided_starts is not None and self._guided_starts.diagnostics is not None:
            tracking = self._training_episodes
            if self._recovery_steps and not self._roll_in:
                tracking = tracking & ~self._recovery_active(state.info["steps"])
            self._guided_starts.diagnostics.record_transitions(
                indices, tracking, self._full_sequence_episodes, failed, masks,
            )
        self.command_manager.compute(dt=control_dt)
        state.info["tracking_reward"] = {
            **{
                name: value for name in reward.__dataclass_fields__
                if name not in {"robot_terms", "total"}
                and (value := getattr(reward, name)) is not None
            },
            **reward.robot_terms,
            "raw_total": reward.total,
            "control_dt": control_dt,
            "total": step_reward,
            "termination": masks,
        }
        self._log_tracking_step(
            state, snapshot, facts, reward, step_reward, object_tracking_mask, contact_timing,
            flashchord_ms,
        )
        if self._video_capture is not None:
            # Snapshot before UniLab increments counters and autoresets failures.
            self._video_capture(
                indices.cpu().numpy(),
                point_errors=point_residuals.norm(dim=-1).mean(dim=-1).cpu().numpy(),
                termination={
                    name: value.cpu().numpy()
                    for name, value in masks.items()
                },
            )
        self.reward_buf = step_reward
        self.obs_buf = observation
        self.reset_terminated.copy_(self.termination_manager.terminated)
        self.reset_time_outs.copy_(self.termination_manager.time_outs)
        self.reset_buf.copy_(self.reset_terminated | self.reset_time_outs)
        return state.replace(
            obs=observation,
            reward=step_reward,
            terminated=self.termination_manager.terminated,
            truncated=self.termination_manager.time_outs,
        )

    def _log_tracking_step(
        self, state, snapshot, facts, reward, step_reward, object_tracking_mask, contact_timing,
        flashchord_ms,
    ) -> None:
        """Publish the step's scalars: errors, control, assistance, timing and reward terms."""
        # Use the true state and the reward's reference frame, before autoreset.
        control_dt = 1.0 / self._program.task_fps
        joint_error, point_residuals = facts["joint_error"], facts["point_residuals"]
        object_orientation_error = facts["object_orientation_error"]
        reference_pose = facts["reference"]["object_root_pose"]
        log = StepLog(self._scalar_sink)
        for name, value in (
            ("object_position_error_m", torch.linalg.vector_norm(
                snapshot["object_pos"] - reference_pose[..., :3], dim=-1
            ).mean()),
            ("object_orientation_error_rad", torch.linalg.vector_norm(
                quaternion_rotation_error(
                    snapshot["object_quat"], reference_pose[..., 3:]
                ),
                dim=-1,
            ).mean()),
            ("object_part_orientation_error_rad", object_orientation_error.mean()),
            ("object_worst_part_orientation_error_rad",
             object_orientation_error.amax(dim=-1).mean()),
            ("object_keypoint_error_m", torch.linalg.vector_norm(point_residuals, dim=-1).mean()),
        ):
            log.scalar(f"Train/Tracking/{name}_mean", value)
        if joint_error.numel():
            log.scalar("Train/Tracking/object_joint_error_rad_mean", joint_error.abs().mean())
        else:
            log.update({"Train/Tracking/object_joint_error_rad_mean": 0.0})
        if facts["wrist_position_error"] is not None:
            log.scalar("Train/Tracking/wrist_position_error_m_mean", torch.linalg.vector_norm(
                facts["wrist_position_error"], dim=-1
            ).mean())
            log.scalar("Train/Tracking/wrist_orientation_error_rad_mean",
                       facts["wrist_orientation_error"].mean())
        if facts["fingertip_position_error"] is not None:
            tip_error = torch.linalg.vector_norm(facts["fingertip_position_error"], dim=-1)
            log.scalar("Train/Tracking/fingertip_error_m_mean", tip_error.mean())
            log.scalar("Train/Tracking/worst_fingertip_error_m_mean",
                       tip_error.amax(dim=-1).mean())
        for name, unit in (("finger_joint", "rad"), ("finger_velocity", "rad_s")):
            if (error := facts[f"{name}_error"]) is not None:
                log.scalar(f"Train/Tracking/{name}_error_rms_{unit}", error.square().mean().sqrt())
        for name, unit in (("linear", "m_s"), ("angular", "rad_s")):
            if (error := facts[f"wrist_{name}_velocity_error"]) is not None:
                log.scalar(f"Train/Tracking/wrist_{name}_velocity_error_{unit}_mean",
                           torch.linalg.vector_norm(error, dim=-1).mean())
        for column, name in enumerate(self._tracking_names):
            log.scalar(
                f"Train/Tracking/part_{name}_orientation_error_rad_mean",
                object_orientation_error[:, column].mean(),
            )
        log.update(self._control_log.values)
        if self._previous_finger_velocity is not None and self._pending_raw_action is not None:
            dofs = self._hand_dofs
            dq = self._reader.values["robot_dq"][:, dofs]
            # Estimate acceleration across policy steps, skipping reset discontinuities.
            valid = state.info["steps"] > 0
            ddq = (dq - self._previous_finger_velocity) / control_dt
            self._previous_finger_velocity.copy_(dq)
            log.scalar("Train/Tracking/finger_acceleration_rms_rad_s2", (
                (ddq.square().mean(dim=1) * valid).sum() / valid.sum().clamp_min(1)
            ).sqrt())
            for key, value in (
                ("finger_velocity_rms_rad_s", dq),
                ("finger_raw_residual_rms", self._pending_raw_action[:, dofs].clamp(-1, 1)),
                ("finger_filtered_residual_rms",
                 self._observation_buffer.last_action[:, dofs].clamp(-1, 1)),
            ):
                log.scalar(f"Train/Tracking/{key}", value.square().mean().sqrt())
        if self._voc_schedule is not None:
            log.update({"Curriculum/voc_scale": self._voc_target,
                        "Curriculum/voc_stage": self._voc_stage})
        if self._recovery is not None:
            # VOC/* diagnostics belong to the curriculum; stabilization-only runs keep their keys.
            log.update({key: value for key, value in self._recovery.log.items()
                        if self._voc_schedule is not None or not key.startswith("VOC/")})
            recovering = self._recovery_active(state.info["steps"])
            log.scalar(
                "Recovery/tracking_steps_mean",
                self._unassisted_steps(state.info["steps"] + 1).float().mean(),
            )
            for name, mask in (("recovery", recovering), ("tracking", ~recovering)):
                log.scalar(
                    f"Recovery/{name}_reward_mean",
                    torch.where(mask, step_reward, 0.0).sum() / mask.sum().clamp_min(1),
                )
        if self._applied_joint_targets is not None:
            self._control_diagnostics.log(
                self._applied_joint_targets, snapshot["robot_q"], self._reader.values, log,
            )
        log.update({f"Perf/Contact/{name}": value for name, value in contact_timing.items()})
        if self._flashchord_contact is not None:
            log.update({"Perf/ContactFlashChord/total_ms": flashchord_ms})
            log.update(self._flashchord_contact.log)
            weights = self._program.reward_extensions.contact_flashchord.weights
            for name, weight in zip(FLASHCHORD_REWARD_TERMS, weights, strict=True):
                if weight != 0:
                    log.scaled(f"RewardStep/{name}_mean", getattr(reward, name).mean(),
                               weight * control_dt)
        log.scalar("RewardStep/total_mean", step_reward.mean())
        log.scaled("RewardStep/early_termination_mean", reward.early_termination.mean(), control_dt)
        for name, weight in (
            *self._program.reward_scales.items(),
            ("object_joint", self._program.reward_extensions.object_joint_weight),
            ("object_orientation", self._program.reward_extensions.object_orientation_weight),
            *self._program.reward_extensions.robot_weights.items(),
            ("contact_event", self._program.reward_extensions.contact_event_weight),
            ("contact_distance", self._program.reward_extensions.contact_distance_weight),
        ):
            if weight == 0:
                continue
            term = (
                reward.robot_terms[name] if name in reward.robot_terms else getattr(reward, name)
            )
            if object_tracking_mask is not None and name.startswith("object_"):
                log.scaled(f"Diagnostics/RewardStep/{name}_raw_mean", term.mean(),
                           weight * control_dt)
                term = torch.where(object_tracking_mask, term, 0.0)
            log.scaled(f"RewardStep/{name}_mean", term.mean(), weight * control_dt)
        # The wrapper forwards only info["log"] to RSL-RL; use fresh scalar values.
        self._tracking_log = log
        if log.sink is None:
            state.info["log"] = {
                name: value if math.isfinite(value) else 0.0 for name, value in log.take().items()
            }

    def _reference_state(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        state = {
            "object_root_pose": self._reference.object_root_pose[indices],
            "object_root_twist": self._reference.object_root_twist[indices],
            "object_q": self._reference.object_q[indices],
            "object_dq": self._reference.object_dq[indices],
            "robot_q": self._reference.robot_q[indices],
            "robot_dq": self._reference.robot_dq[indices],
        }
        return state

    def _action_base(self, indices, *, terminal_observation=False):
        if self._program.has_action_reference:
            index = (
                indices.clamp_max(self._program.frame_count - 2)
                if terminal_observation
                else indices
            )
            return self._reference.action_base_q[index], self._reference.action_base_wrist_pose[
                index
            ]
        return (
            self._reference.robot_q[indices],
            self._wrist_reference(indices),
        )

    def _reference_object_twist(self, indices: torch.Tensor) -> torch.Tensor:
        return self._reference_root_twist(indices, self._reference.object_root_pose)

    def _reference_root_twist(self, indices, poses):
        """Centered pose differences; at frame zero the forward difference if the sequence
        starts with the velocity of the demonstration, otherwise zero."""
        previous = (indices - 1).clamp_min(0)
        following = (indices + 1).clamp_max(self._program.frame_count - 1)
        previous_pose = poses[previous]
        following_pose = poses[following]
        dt = (following - previous).float() / self._program.task_fps
        dt = dt.clamp_min(torch.finfo(torch.float32).eps)
        dt = dt.reshape(-1, *([1] * (following_pose.ndim - 1)))
        linear = (following_pose[..., :3] - previous_pose[..., :3]) / dt
        angular = (
            quaternion_rotation_error(
                previous_pose[..., 3:],
                following_pose[..., 3:],
            )
            / dt
        )
        if not self._program.demo_initial_velocity:
            first = indices == 0
            linear[first] = 0.0
            angular[first] = 0.0
        return torch.cat((linear, angular), dim=-1)

    def _uniform_noise(self, shape, half_range):
        values = torch.rand(shape, device=self.device, generator=self._rng)
        return (2 * values - 1) * half_range

    def _open_held_fingers(self, reference, held):
        """FlashCHORD's held reset: finger joints start at u * reference, u ~ U[0, openness).

        Only the physical state changes; targets still start at the reference and close
        the hand during the hold.
        """
        hand = self._hand_indices
        robot_q = reference["robot_q"]
        fingers = robot_q[:, hand]
        factor = torch.rand(
            (len(robot_q), 1), device=self.device, generator=self._rng,
        ) * self._finger_openness
        limits = self._robot_q_limits[hand]
        opened = torch.minimum(torch.maximum(factor * fingers, limits[:, 0]), limits[:, 1])
        robot_q[:, hand] = torch.where(held[:, None], opened, fingers)

    def _add_reference_noise(self, reference):
        """Perturb reference positions in place; velocities follow the perturbed poses."""
        from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
            perturb_quaternion,
        )

        config = self._lifecycle["reference_noise"]
        linear = float(config["position_half_range_m"])
        angular = float(config["angle_half_range_rad"])
        robot_q = reference["robot_q"]
        reference["robot_q"] = torch.minimum(
            torch.maximum(
                self._layout.integrate(robot_q, self._uniform_noise(
                    (len(robot_q), self._layout.nv), self._robot_noise_scale
                )),
                self._robot_q_limits[:, 0],
            ),
            self._robot_q_limits[:, 1],
        )
        pose = reference["object_root_pose"]
        reference["object_root_pose"] = torch.cat((
            pose[..., :3] + self._uniform_noise(pose[..., :3].shape, linear),
            perturb_quaternion(pose[..., 3:], angular, self._rng, enabled=True),
        ), dim=-1)
        if reference["object_q"].shape[1]:
            object_q = reference["object_q"]
            reference["object_q"] = torch.minimum(
                torch.maximum(
                    object_q + self._uniform_noise(object_q.shape, angular),
                    self._object_q_limits[:, 0],
                ),
                self._object_q_limits[:, 1],
            )

    def _observation(
        self, indices, *, snapshot, episode_steps, facts=None,
    ) -> dict[str, torch.Tensor]:
        recovery = None
        if self._recovery_observation:
            recovery = (
                torch.where(
                    self._recovery_lengths > 0,
                    (1 - episode_steps.float() / self._recovery_steps).clamp(0, 1), 0.0,
                )
                if self._recovery_steps
                else torch.zeros_like(episode_steps, dtype=torch.float32)
            )
        elif self._roll_in_observation:
            recovery = self._recovery_active(episode_steps).float()
        contract = self._program.observation_contract
        shared = (
            contract, self._observation_buffer,
            {name: getattr(self._reference, name)
             for name in ("robot_q", "object_root_pose", "object_q")},
            indices, self._action_base(indices, terminal_observation=True)[0],
            self._reference.action_scales, self._program.frame_count,
        )
        check = self._scalar_sink is None
        layout = self._layout if self._layout.has_pose else None
        return {
            "obs": build_joint_group_observation(
                "obs", *shared, recovery=recovery, layout=layout, check=check,
            ),
            "critic": build_joint_group_observation(
                "critic", *shared, recovery=recovery, layout=layout, check=check,
                privileged=self._critic_privileged_terms(
                    indices, snapshot, episode_steps, facts,
                ),
            ),
        }

    def _tracking_facts(self, indices, snapshot, numerics, steps):
        """Errors at reference frame k, cleaned once for reward, termination and critic."""
        reference = self._reference_state(indices)
        point_residuals = self._point_residuals(indices).reshape(self.num_envs, -1, 3)
        numerics.check("point_distance", point_residuals.norm(dim=-1))
        facts = {
            "reference": reference,
            "joint_error": snapshot["object_joint"] - reference["object_q"],
            "point_residuals": numerics.clean("point_residuals", point_residuals),
            "object_orientation_error": numerics.clean(
                "object_orientation_error", self._object_orientation_errors(indices)
            ),
            "table_forces": numerics.clean("table_forces", self._table_normal_forces()),
            "linear_velocity_error": None,
            "angular_velocity_error": None,
            "wrist_position_error": None,
            "wrist_orientation_error": None,
            "fingertip_position_error": None,
            "finger_joint_error": None,
            "finger_velocity_error": None,
            "wrist_linear_velocity_error": None,
            "wrist_angular_velocity_error": None,
        }
        rewarded = self._program.reward_extensions.hand_errors
        if "finger_joint_error" in rewarded:
            facts["finger_joint_error"] = (
                snapshot["robot_q"][:, self._hand_indices]
                - reference["robot_q"][:, self._hand_indices]
            )
        if "finger_velocity_error" in rewarded:
            facts["finger_velocity_error"] = numerics.clean(
                "finger_velocity_error",
                self._reader.values["robot_dq"][:, self._hand_dofs]
                - reference["robot_dq"][:, self._hand_dofs],
            )
        if self._wrist_velocity_rewarded:
            error = numerics.clean(
                "wrist_twist_error", self._wrist_twist() - self._reference.wrist_twist[indices]
            )
            facts["wrist_linear_velocity_error"] = error[..., :3]
            facts["wrist_angular_velocity_error"] = error[..., 3:]
        if self._hand_errors:
            wrist_position_error, wrist_orientation_error = self._wrist_errors(indices)
            facts["wrist_position_error"] = numerics.clean(
                "wrist_position_error", wrist_position_error
            )
            facts["wrist_orientation_error"] = numerics.clean(
                "wrist_orientation_error", wrist_orientation_error
            )
            if hasattr(self._reference, "fingertip_position"):
                facts["fingertip_position_error"] = numerics.clean(
                    "fingertip_position_error",
                    self._reader.body_pose(self._program.fingertip_bodies)[0]
                    - self._reference.fingertip_position[indices],
                )
        weights = self._program.reward_scales
        if (
            weights["object_linear_velocity"] > 0 or weights["object_angular_velocity"] > 0
            or "object_velocity_error"
            in self._program.observation_contract.get("critic_privileged_terms", ())
        ):
            current_linear_velocity, current_angular_velocity = self._object_velocity()
            target_twist = self._reference_object_twist(indices)
            if self._recovery_steps and not self._roll_in:
                target_twist[self._recovery_active(steps)] = 0
            facts["linear_velocity_error"] = current_linear_velocity - target_twist[..., :3]
            angular = current_angular_velocity - target_twist[..., 3:]
            if self._ignored_rotation_axis is not None:
                axis = rotate_vectors_wxyz(snapshot["object_quat"], self._ignored_rotation_axis)
                angular = angular - (angular * axis).sum(-1, keepdim=True) * axis
            facts["angular_velocity_error"] = angular
        return facts

    def _critic_privileged_terms(self, indices, snapshot, steps, facts):
        names = self._program.observation_contract["critic_privileged_terms"]
        if facts is None and set(names) & {
            "object_tracking_error", "object_velocity_error", "table_contact_force",
        }:
            # A reset state: the same errors against its own reference frame.
            facts = self._tracking_facts(
                indices, snapshot, NumericalStep(self.num_envs, self.device), steps,
            )
        terms = {}
        batch = self.num_envs
        for name in names:
            if name == "object_state_history":
                continue  # The shared builder reads the clean history directly.
            if name == "fingertips_pos":
                value = self._reader.body_pose(self._program.fingertip_bodies)[0]
            elif name == "hand_joint_vel":
                value = self._reader.values["robot_dq"][:, self._hand_dofs]
            elif name == "joint_target_history":
                history = self._joint_target_history
                value = torch.cat((
                    history.targets[:, 1] / history.scales,
                    history.targets[:, 0] / history.scales,
                    history.count[:, None].float() / 2,
                ), dim=1)
            elif name == "object_tracking_error":
                # Per object: position, rotation vector, mean keypoint distance; then joints.
                pose = facts["reference"]["object_root_pose"]
                distance = _group_means(
                    facts["point_residuals"].norm(dim=-1), self._program.object_point_counts
                )
                value = torch.cat((
                    torch.cat((
                        snapshot["object_pos"] - pose[..., :3],
                        quaternion_rotation_error(snapshot["object_quat"], pose[..., 3:]),
                        distance.reshape(*pose.shape[:-1], 1),
                    ), dim=-1).reshape(batch, -1),
                    facts["joint_error"],
                ), dim=1)
            elif name == "object_velocity_error":
                joint_velocity = self._reader.values["object_dq"]
                value = torch.cat((
                    torch.cat((
                        facts["linear_velocity_error"], facts["angular_velocity_error"],
                    ), dim=-1).reshape(batch, -1),
                    joint_velocity - facts["reference"]["object_dq"],
                ), dim=1)
            elif name == "voc_scale":
                # FlashCHORD's critic context: the scale of the next step and the target.
                value = torch.stack((
                    self._voc_row_scale(steps), self._voc_scale.expand(batch),
                ), dim=1)
            elif name == "table_contact_force":
                # Bounded by 0.01 so EnsembleUnitBatchNorm (eps 1e-5) keeps rare
                # contacts near three standard deviations.
                value = 0.01 * (
                    facts["table_forces"].abs()
                    / self._program.table_contact_force_threshold_n
                ).clamp(0, 1)
            terms[name] = value
        return terms

    def _snapshot(self, indices):
        """The task state as it is observed at these reference frames."""
        values = self._reader.read()
        pose = values["object_root_pose"]
        return {
            "object_pos": pose[..., :3],
            "object_quat": self._observed_rotation(
                pose[..., 3:], self._reference.object_root_pose[indices][..., 3:]
            ),
            "object_joint": values["object_q"],
            "robot_q": values["robot_q"],
        }

    def _observed_rotation(self, current, target):
        """An object rotation without its error about the ignored axis."""
        if self._ignored_rotation_axis is None:
            return current
        return without_axis_rotation(current, target, self._ignored_rotation_axis)

    def _wrist_pose(self):
        pos, quat = self._reader.body_pose(self._program.wrist_body_names)
        return torch.cat(
            [
                body_frame_pose(pos[:, i], quat[:, i], self._reference.wrist_local_pose[i])
                for i in range(self._wrist_count)
            ],
            dim=1,
        )

    def _wrist_twist(self):
        """World linear and wrist-frame angular velocity of each wrist, ``(envs, wrists, 6)``."""
        names = self._program.wrist_body_names
        _, quat = self._reader.body_pose(names)
        linear, angular = self._reader.body_twist(names)
        return body_frame_twist(quat, linear, angular, self._reference.wrist_local_pose)

    def _wrist_reference(self, indices):
        return self._reference.wrist_reference[indices]

    def _object_velocity(self):
        """World-frame root-origin linear and angular velocity of each object."""
        twist = self._reader.values["object_root_twist"]
        return twist[..., :3], twist[..., 3:]

    def _wrist_errors(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        current = self._wrist_pose().reshape(self.num_envs, -1, 7)
        target = self._wrist_reference(indices).reshape(self.num_envs, -1, 7)
        position = current[:, :, :3] - target[:, :, :3]
        angle = torch.linalg.vector_norm(
            quaternion_rotation_error(
                current[:, :, 3:].reshape(-1, 4), target[:, :, 3:].reshape(-1, 4)
            ).reshape(self.num_envs, -1, 3),
            dim=-1,
        )
        return position, angle

    def _object_supported(self):
        """Objects with any contact against a static support, from the last physics step."""
        sensors = self._program.object_support_sensor_names
        supported = torch.zeros(
            (self.num_envs, len(sensors)), dtype=torch.bool, device=self.device
        )
        for column, names in enumerate(sensors):
            for name in names:
                supported[:, column] |= self._reader.values[name].reshape(-1) > 0
        return supported

    def _table_normal_forces(self):
        if not self._program.table_sensor_names:
            return None
        # Netforce is world-frame, so per-geom z components sum to the fingertip total.
        return torch.stack(
            [
                sum(
                    self._reader.values[name][..., 2].reshape(self.num_envs)
                    for name in names
                )
                for names in self._program.table_sensor_names
            ],
            dim=1,
        )

    def _point_residuals(self, indices: torch.Tensor) -> torch.Tensor:
        """Compute flattened world-frame residuals for every named tracking point.

        Args:
            indices: One reference index for every vectorized environment.

        Returns:
            Flattened current-minus-reference point residual batch.
        """
        if not self._tracking_names:
            return torch.zeros((self.num_envs, 0), device=self.device)
        positions, quaternions = self._reader.body_pose(
            tuple(self._program.tracking_parts[name].body_name for name in self._tracking_names)
        )
        residuals: list[torch.Tensor] = []
        for column, name in enumerate(self._tracking_names):
            tracking = self._tracking[name]
            local = tracking.local_positions[None, :, :]
            rotation = self._observed_rotation(
                quaternions[:, column], tracking.world_quaternions[indices]
            )
            current = positions[:, column, None, :] + rotate_vectors_wxyz(
                rotation[:, None, :], local
            )
            target = tracking.world_positions[indices]
            residuals.append((current - target).reshape(self.num_envs, -1))
        return torch.cat(residuals, dim=1)

    def _object_orientation_errors(self, indices: torch.Tensor) -> torch.Tensor:
        """Return each part's shortest angle to the reference, in radians."""
        current = self._reader.body_pose(
            tuple(self._program.tracking_parts[name].body_name for name in self._tracking_names)
        )[1]
        target = torch.stack(
            [self._tracking[name].world_quaternions[indices] for name in self._tracking_names],
            dim=1,
        )
        current = self._observed_rotation(current, target)
        return torch.linalg.vector_norm(
            quaternion_rotation_error(current.reshape(-1, 4), target.reshape(-1, 4)),
            dim=-1,
        ).reshape(self.num_envs, -1)


def make_reference_tracking(
    cfg: ReferenceTrackingCfg,
    num_envs: int = 1,
    backend_type: str = "mujoco",
) -> ReferenceTracking:
    """Create the job-local TRACKING task through UniLab's public environment factory.

    The scene's entity selectors drive backend construction on every backend:
    UniLab derives the base body and the tracked bodies from them, so the task
    passes no backend-specific keyword arguments.

    Args:
        cfg: Registry-materialized task configuration.
        num_envs: Number of vectorized environments.
        backend_type: Requested UniLab simulation backend.

    Returns:
        Materialized TRACKING tracking task.
    """
    if cfg.mode not in {"training", "evaluation", "playback_final"}:
        raise ValueError("TRACKING task mode must be training, evaluation, or playback_final")
    program = load_task_program(cfg.task_spec_path)
    if cfg.continue_after_failure and cfg.mode != "playback_final":
        raise ValueError("continue_after_failure is a playback_final option")
    if cfg.playback_disturbance is not None and cfg.mode != "playback_final":
        raise ValueError("playback_disturbance is a playback_final option")
    from leanretarget.physics_retarget.tracking.terms.object_recovery import (
        recovery_step_count,
        stabilization_options,
    )

    # Evaluation keeps the saved observation layout but never enables assistance.
    cfg.reset_stabilization = (
        stabilization_options(cfg.reset_stabilization) if cfg.mode == "training" else None
    )
    if cfg.mode != "training":
        cfg.voc_curriculum = None
    recovery_steps = 0
    if cfg.reset_stabilization is not None:
        recovery_term = (
            "is_reset_recovery" if cfg.reset_stabilization["mode"] == "voc_roll_in"
            else "recovery_remaining"
        )
        if program.lifecycle["recovery_observation"] != recovery_term:
            raise ValueError("reset stabilization requires its saved recovery observation")
        recovery_steps = recovery_step_count(cfg.reset_stabilization, 1.0 / program.task_fps)
    _validate_task_clock(program)
    cfg.scene = SceneCfg(
        model_file=str(program.scene_xml),
        default_keyframe_name=program.initial_keyframe,
        entities=tracking_entities(program, SceneNames(program)),
    )
    from leanretarget.physics_retarget.tracking.terms.manager import configure_manager_terms

    configure_manager_terms(cfg, program)
    cfg.sim_dt = program.sim_dt
    if cfg.playback_physics_hz is not None:
        if cfg.mode != "playback_final":
            raise ValueError("playback_physics_hz is only supported in playback_final")
        cfg.sim_dt = 1.0 / cfg.playback_physics_hz
    cfg.ctrl_dt = 1.0 / program.task_fps
    cfg.max_episode_seconds = (program.max_episode_steps + recovery_steps) / program.task_fps
    # UniSim emits local-frame body sensors only when a declared body is
    # supplied as ``base_name``. Use one root as the sensor anchor; named
    # tracking and generalized-state reads above cover every object.
    preserve_unisim_mesh_hull_limits()
    read_joint_limits_by_name()
    return make_manager_based_rl_env(cfg, num_envs, backend_type, env_cls=ReferenceTracking)


def _validate_task_clock(program: TrackingTaskProgram) -> None:
    """Require the task clock to map exactly onto an integral physics substep count.

    Args:
        program: Validated finite TRACKING task program.

    Returns:
        None.
    """
    ratio = 1.0 / (program.task_fps * program.sim_dt)
    substeps = round(ratio)
    if (
        substeps <= 0
        or not math.isclose(ratio, substeps, rel_tol=0.0, abs_tol=1.0e-9)
        or substeps != program.control_decimation
    ):
        raise ValueError(
            "TRACKING task_fps, sim_dt, and control_decimation must describe the same clock"
        )


def _validate_materialized_scene(
    backend: object,
    program: TrackingTaskProgram,
    tracking_body_ids: np.ndarray,
) -> None:
    """Validate recipe-owned collision semantics through public backend metadata.

    Args:
        backend: Materialized UniSim backend exposing geom metadata.
        program: Validated task program with a scene manifest path.
        tracking_body_ids: Scene body IDs of the bodies whose state the task reads.

    Returns:
        None.
    """
    manifest = read_json(program.scene_manifest)
    if manifest.get("schema_version") != "leanretarget.rl_tracking_scene.v1":
        raise ValueError("task scene manifest has an unsupported schema")
    scene = mapping(manifest.get("scene"), "scene manifest scene")
    if tuple(scene.get("robot_joint_order", ())) != program.robot_joint_names:
        raise ValueError("scene manifest robot order does not match the task program")
    collision = mapping(manifest.get("collision"), "scene manifest collision")
    expected_object = mapping(collision.get("object"), "scene object collision")
    geom_names = backend.get_geom_names()
    geom_body_ids = np.asarray(backend.get_geom_body_ids(), dtype=np.intp)
    contype, conaffinity = backend.get_geom_contact_masks()
    indices = {name: index for index, name in enumerate(geom_names)}
    expected_geoms = scene.get("object_collision_geoms")
    if not isinstance(expected_geoms, list) or not expected_geoms:
        raise ValueError("scene manifest must declare object collision geoms")
    for name in expected_geoms:
        if not isinstance(name, str) or name not in indices:
            raise ValueError(f"scene object collision geom is absent: {name!r}")
        index = indices[name]
        if int(geom_body_ids[index]) not in set(np.asarray(tracking_body_ids, dtype=np.intp)):
            raise ValueError(f"scene object collision geom has unexpected body: {name!r}")
        if int(contype[index]) != int(expected_object["contype"]) or int(conaffinity[index]) != int(
            expected_object["conaffinity"]
        ):
            raise ValueError(f"scene object collision mask drifted: {name!r}")
    table = collision.get("table")
    if table is not None:
        expected_table = mapping(table, "scene table collision")
        table_index = indices.get("table_surface")
        if table_index is None:
            raise ValueError("scene manifest enables a table but table_surface is absent")
        if int(contype[table_index]) != int(expected_table["contype"]) or int(
            conaffinity[table_index]
        ) != int(expected_table["conaffinity"]):
            raise ValueError("scene table collision mask drifted")
