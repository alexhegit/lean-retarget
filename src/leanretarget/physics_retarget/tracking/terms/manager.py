"""Task-owned UniLab Manager terms for reference tracking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from unilab.base.reset_selection import is_reset_selection
from unilab.managers import (
    ActionTerm,
    ActionTermCfg,
    CommandTerm,
    CommandTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    ResetOwner,
    ResetOwnerCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

from leanretarget.physics_retarget.tracking.backend.state import merge_rows_
from leanretarget.physics_retarget.tracking.backend.step_graph import StepLog
from leanretarget.physics_retarget.tracking.terms.tensor_reward import (
    compute_tracking_reward,
    scale_reward_by_control_dt,
)
from leanretarget.physics_retarget.tracking.terms.termination import termination_masks


@dataclass(kw_only=True)
class TrackingActionTermCfg(ActionTermCfg):
    def build(self, env):
        return TrackingActionTerm(self, env)


class TrackingActionTerm(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw_action = torch.zeros(
            (env.num_envs, self.action_dim), dtype=torch.float32, device=env.device
        )
        self._processed_action = torch.zeros_like(self._raw_action)

    @property
    def action_dim(self):
        return len(self._env._program.action_names)

    @property
    def raw_action(self):
        return self._raw_action

    def process_actions(self, actions):
        env = self._env
        self._raw_action.copy_(actions)
        # A fixed carrier: the captured update segment reads it by address.
        if env._pending_raw_action is None:
            env._pending_raw_action = torch.zeros_like(actions)
        env._pending_raw_action.copy_(actions)
        env._observation_buffer.last_action.copy_(actions)
        # Targets are q-layout; residuals have one entry per tangent dof. A pose target is the
        # base pose moved by the residual: translated in the world, rotated in the hand frame.
        layout = env._layout
        base_q = env._action_base(env._action_reference_indices)[0]
        scale = env._reference.action_scales
        residual = actions.clamp(-1, 1) * scale
        raw_targets = layout.integrate(base_q, residual)
        targets = (
            raw_targets.clamp(env._ctrl_range[:, 0], env._ctrl_range[:, 1])
            if env._target_limited
            else raw_targets
        )
        saturated = raw_targets != targets
        if env._target_lpf is not None:
            targets = env._target_lpf(targets, env._previous_joint_target)
        env._observation_buffer.record_action(targets, base_q)
        target_delta = torch.abs(layout.difference(targets, env._previous_joint_target)) / scale
        base_delta = torch.abs(layout.difference(base_q, env._previous_action_base)) / scale
        residual_delta = torch.abs(residual - env._previous_clipped_residual) / scale
        log = StepLog(env._scalar_sink)
        log.scalar(
            "Train/Control/target_saturation_fraction", saturated.float().mean()
        )
        log.scalar("Train/Control/joint_target_delta_normalized_mean", target_delta.mean())
        log.scalar(
            "Train/Control/joint_target_delta_normalized_per_env_max_mean",
            target_delta.amax(dim=1).mean(),
        )
        log.scalar("Train/Control/action_base_delta_normalized_mean", base_delta.mean())
        log.scalar(
            "Train/Control/clipped_residual_delta_normalized_mean", residual_delta.mean()
        )
        env._control_log = log
        env._previous_joint_target[:] = targets
        env._previous_action_base[:] = base_q
        env._previous_clipped_residual[:] = residual
        if env._joint_target_history is not None:
            history = env._joint_target_history
            history.update(targets, base_q)
            for name, squared in history.squared_accelerations.items():
                self._log_acceleration(name, squared, history, log)
        applied = env._action_lag.apply(targets) if env._action_lag is not None else targets
        if env._observation_buffer.bias_enabled:
            applied = applied - env._observation_buffer.robot_q_bias
        self._processed_action = applied

    def _log_acceleration(self, name, squared, history, log):
        """Statistics of one acceleration cost over rows with two executed commands.

        Full-width masked reductions keep the shapes fixed for the captured
        action segment; rows without a cost contribute zero.
        """
        env = self._env
        prefix = f"Train/Control/joint_target_acceleration_{name}"
        valid, count = history.valid, history.valid.sum()
        present = count > 0
        cost = squared.mean(dim=1)
        total = (cost * valid).sum() / count.clamp_min(1)
        # Linear interpolation between order statistics, as torch.quantile does.
        # Invalid rows sort behind the valid ones as +inf, so both neighbours are
        # gathered from valid rows (a 0-d tensor index would read the device).
        ordered = torch.sort(cost.masked_fill(~valid, float("inf"))).values
        rank = 0.95 * (count - 1).to(cost.dtype)
        lower = rank.floor().to(torch.int64).clamp_min(0)
        upper = torch.minimum(lower + 1, (count - 1).clamp_min(0))
        low = ordered.gather(0, lower.reshape(1))[0]
        high = ordered.gather(0, upper.reshape(1))[0]
        log.scalar(f"{prefix}_mean", torch.where(present, total, 0.0))
        log.scalar(
            f"{prefix}_step_p95_mean",
            torch.where(present, low + (rank - lower) * (high - low), 0.0),
        )
        log.scalar(
            f"{prefix}_step_max_mean",
            torch.where(present, cost.masked_fill(~valid, float("-inf")).max(), 0.0),
        )
        log.scalar(f"{prefix}_valid_fraction", valid.float().mean())
        for group_name, index in env._acceleration_group_indices.items():
            group = (squared[:, index].sum(dim=1) * valid).sum()
            log.scalar(
                f"{prefix}_{group_name}_contribution",
                torch.where(present, group / count.clamp_min(1) / history.scales.numel(), 0.0),
            )

    def apply_actions(self):
        env = self._env
        env._applied_joint_targets = self._processed_action
        # Fingers take position targets; each pose joint's servo takes its world pose.
        env._write_joint_targets(self._processed_action)

    # ``reset`` takes UniLab's fixed-shape ``ResetSelection`` as well as env ids.
    supports_reset_selection = True

    def reset(self, env_ids=None):
        env = self._env
        info = env._current_reset_info
        base_q = env._action_base(info["reference_index"])[0]
        if info["reference_noise"]:
            base_q = env._layout.integrate(
                base_q,
                env._uniform_noise((len(base_q), env._layout.nv), env._robot_noise_scale),
            )
        if is_reset_selection(env_ids):
            # Full-width values; rows outside the selection keep their episode.
            selected = (
                base_q.clamp(env._ctrl_range[:, 0], env._ctrl_range[:, 1])
                if env._target_limited
                else base_q
            )
            merge_rows_(env._previous_joint_target, env_ids, selected)
            merge_rows_(env._previous_action_base, env_ids, base_q)
            merge_rows_(env._previous_clipped_residual, env_ids, 0)
            if env._action_lag is not None:
                raise NotImplementedError("action lag needs row-indexed resets")
            return
        env._previous_joint_target[env_ids] = (
            base_q.clamp(env._ctrl_range[:, 0], env._ctrl_range[:, 1])
            if env._target_limited
            else base_q
        )
        env._previous_action_base[env_ids] = base_q
        env._previous_clipped_residual[env_ids] = 0
        if env._action_lag is not None:
            env._action_lag.reset(env_ids, env._previous_joint_target[env_ids])


class TrackingObservation:
    # ``reset`` takes UniLab's fixed-shape ``ResetSelection`` as well as env ids.
    supports_reset_selection = True

    def __init__(self, cfg, env):
        self._env = env
        self._group = cfg.params["group"]
        self.observation_width = cfg.params["width"]

    def bind_read_phase(self):
        return

    def reset(self, env_ids):
        # UniLab resets every observation group; the shared task buffer and the
        # reset-phase context are published once.
        if self._group == "obs":
            self._env._enter_reset_phase(env_ids)
        self._env._observation_cache = None

    def __call__(self, env, group, width):
        del group, width
        if env._observation_cache is None:
            context = env._observation_context
            if context["phase"] == "reset" and env.masked_autoreset:
                # Built in place: UniLab's masked autoreset captures the whole reset,
                # so this build must not launch the separate reset-observation graph.
                env._observation_cache = env._observation(
                    context["indices"],
                    snapshot=context["snapshot"],
                    episode_steps=context["episode_steps"],
                    facts=None,
                )
            elif context["phase"] == "reset" and env._use_step_graph():
                # Same build as the eager branch below, captured and replayed.
                env._observation_cache = env._step_graph.reset_observation(context)
            else:
                if context["phase"] == "step" and not context["buffer_updated"]:
                    env._observation_buffer.update(
                        **context["snapshot"], check=env._scalar_sink is None,
                    )
                    context["buffer_updated"] = True
                env._observation_cache = env._observation(
                    context["indices"],
                    snapshot=context["snapshot"],
                    episode_steps=context["episode_steps"],
                    facts=context["facts"],
                )
        return env._observation_cache[self._group]


@dataclass(kw_only=True)
class TrackingReferenceCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (0.0, 0.0)

    def build(self, env):
        return TrackingReferenceCommand(self, env)


class TrackingReferenceCommand(CommandTerm):
    # ``reset`` takes UniLab's fixed-shape ``ResetSelection`` as well as env ids.
    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reset_plan = None
        self._selection = False

    @property
    def command(self):
        state = self._env._state
        if state is not None and "reference_index" in state.info:
            return state.info["reference_index"]
        return self._env._reference_start_indices

    def reset(self, env_ids=None, *, publish_metrics=True):
        del publish_metrics
        self._selection = is_reset_selection(env_ids)
        self.reset_plan = self._env._build_reset_plan(env_ids)
        return {}

    def compute(self, dt):
        del dt
        self._env._state.info["reference_index"] = self._env._tracking_step["indices"]

    def refresh_reset(self, reset_mask):
        info = self._env._current_reset_info
        reference_index = self._env._state.info.setdefault(
            "reference_index",
            torch.zeros(self._env.num_envs, dtype=torch.int64, device=self._env.device),
        )
        if self._selection:
            # A full-width index table merges through the mask; the plan's rows
            # outside the selection never became an episode.
            reference_index.copy_(torch.where(reset_mask, info["reference_index"], reference_index))
        else:
            reference_index[reset_mask] = info["reference_index"]

    def post_compute_reset(self):
        return

    def _update_metrics(self):
        return

    def _resample_command(self, reset_mask):
        del reset_mask

    def _update_command(self):
        return


class TrackingResetOwner(ResetOwner):
    # Both boundaries take UniLab's fixed-shape ``ResetSelection`` as well as env ids.
    supports_reset_selection = True

    def reset_transaction(self, env_ids):
        """Stage the reference state of the selected rows; UniLab commits the transaction."""
        env = self._env
        env.command_manager.reset(env_ids)
        command = env.command_manager.get_term("reference")
        state, info = command.reset_plan
        if env._recovery is not None:
            if is_reset_selection(env_ids):
                raise NotImplementedError("reset stabilization needs row-indexed resets")
            env._recovery.reset(
                env_ids,
                env._reference.object_root_pose[info["reference_index"]],
                info["reference_index"],
            )
        env._stage_reset_state(env_ids, state)
        env._current_reset_info = info
        return {}

    def reset_committed(self, env_ids):
        env = self._env
        if env._joint_target_history is not None:
            env._joint_target_history.reset(env_ids)
        if env._video_capture is not None:
            info = env._current_reset_info
            if is_reset_selection(env_ids):
                # A selection carries no row indices; the eager masked path
                # materialized them for this hook before running the reset.
                ids = env._masked_reset_ids
                index = info["reference_index"][ids]
            else:
                ids, index = env_ids, info["reference_index"]
            env._video_capture(index.cpu().numpy(), reset_ids=ids.cpu().numpy())
        return {}


class TrackingRandomizationEvent:
    # Reset dispatch takes UniLab's fixed-shape ``ResetSelection`` as well as env ids.
    supports_reset_selection = True

    def __init__(self, cfg, env):
        self._env = env
        self._schedule = cfg.params["schedule"]

    def __call__(self, env, env_ids, **kwargs):
        del kwargs
        if self._schedule == "step":
            env._apply_interval_wrench()
            return
        if is_reset_selection(env_ids):
            # Fixed-shape reset: every row staged its init-scheduled terms at its
            # row-indexed bootstrap reset and nothing else may be due here. The
            # verdict is published with the env's other fail-closed checks.
            pending = env._randomization.masked_startup_pending(env_ids)
            if pending is not None:
                env.require(
                    torch.logical_not(pending.any()), "reset.startup_randomization",
                    "init-scheduled randomization requires the row's bootstrap reset",
                )
            env._randomization.stage_reset(env_ids, env.step_counter)
            return
        # The first reset of each row also stages its init-scheduled terms, so
        # every model update commits inside UniLab's reset transaction.
        env._randomization.stage_reset(env_ids, env.step_counter)


def tracking_termination(env, reason):
    if reason == "time_out":
        state = env._tracking_step["state"]
        info = dict(state.info)
        info["steps"] = info["steps"] + 1
        probe = state.replace(info=info, terminated=env.termination_manager.terminated)
        return env._compute_truncated(probe)
    context = env._tracking_step
    masks = context.get("termination_masks")
    if masks is None:
        facts = context["facts"]
        masks = termination_masks(
            episode_steps=env._unassisted_steps(context["state"].info["steps"] + 1),
            max_episode_steps=env._program.max_episode_steps,
            keypoint_residuals=facts["point_residuals"],
            object_point_counts=env._program.object_point_counts,
            object_orientation_error_rad=facts["object_orientation_error"],
            demo_end=context["indices"] >= env._program.frame_count - 1,
            table_normal_forces=facts["table_forces"],
            object_deviation_threshold=env._program.root_drop_limit_m,
            table_force_threshold=env._program.table_contact_force_threshold_n,
            object_orientation_threshold_deg=env._program.object_orientation_threshold_deg,
            object_deviation_enabled=env._program.object_deviation_enabled,
            object_orientation_enabled=env._program.object_orientation_enabled,
            object_joint_enabled=env._program.object_joint_enabled,
            object_joint_threshold_deg=env._program.object_joint_threshold_deg,
            object_joint_error_rad=facts["joint_error"],
            fingertip_position_error=facts["fingertip_position_error"],
            wrist_position_error=facts["wrist_position_error"],
            wrist_orientation_error_rad=facts["wrist_orientation_error"],
            fingertip_deviation_threshold_m=env._program.fingertip_deviation_threshold_m,
            wrist_deviation_threshold_m=env._program.wrist_deviation_threshold_m,
            wrist_orientation_threshold_deg=env._program.wrist_orientation_threshold_deg,
        )
        masks["non_finite_observation"] = context["numerics"].bad.clone()
        context["termination_masks"] = masks
    if reason != "demo_end" and env._cfg.continue_after_failure:
        # Recorded above, but the episode continues.
        return torch.zeros_like(masks[reason])
    return masks[reason]


def tracking_reward(env):
    context = env._tracking_step
    numerics = context["numerics"]
    dones = env.termination_manager._term_dones
    failed = numerics.bad | dones["object_deviation"] | dones["object_orientation"]
    failed = failed | dones["object_joint"] | dones["table_contact"]
    failed = failed | dones["fingertip_deviation"] | dones["wrist_deviation"]
    failed = failed | dones["wrist_orientation"]
    reward_inputs = context["reward_inputs"]
    for name, value in reward_inputs.items():
        numerics.check(name, value)
    reward = compute_tracking_reward(
        **{name: numerics.replace(value) for name, value in reward_inputs.items()},
        object_point_counts=env._program.object_point_counts,
        object_tracking_mask=context["object_tracking_mask"],
        raw_action=(
            env._pending_raw_action if env._pending_raw_action is not None
            else env._observation_buffer.last_action
        ),
        failed=failed | numerics.bad,
        object_part_counts=env._program.object_part_counts,
        reward_extensions=env._program.reward_extensions,
        weights=dict(env._program.reward_scales),
        parameters=env._program.reward_parameters,
        # Inputs are already isolated per row; a captured step cannot raise here.
        validate=env._scalar_sink is None,
    )
    control_dt = 1.0 / env._program.task_fps
    terms = {name: getattr(reward, name) for name in reward.__dataclass_fields__}
    robot_terms = terms.pop("robot_terms")
    for name, value in (*terms.items(), *robot_terms.items()):
        numerics.check(f"reward_{name}", value)
    step_reward = numerics.clean(
        "step_reward",
        scale_reward_by_control_dt(
            numerics.replace(reward.total), control_dt, validate=env._scalar_sink is None,
        ),
    )
    context["reward"] = type(reward)(
        **{name: numerics.replace(value) for name, value in terms.items()},
        robot_terms={name: numerics.replace(value) for name, value in robot_terms.items()},
    )
    context["step_reward"] = step_reward
    return step_reward


def configure_manager_terms(cfg, program):
    cfg.policy_observation_group = "obs"
    cfg.critic_observation_group = "critic"
    cfg.scale_rewards_by_dt = False
    cfg.actions = {"tracking": TrackingActionTermCfg(entity_name="robot")}
    cfg.observations = {
        group: ObservationGroupCfg(
            terms={
                group: ObservationTermCfg(
                    func=TrackingObservation,
                    params={"group": group, "width": layout["width"]},
                )
            },
            nan_policy="disabled",
        )
        for group, layout in program.observation_contract["layout"].items()
    }
    reasons = (
        "demo_end",
        "object_deviation",
        "object_orientation",
        "object_joint",
        "table_contact",
        "fingertip_deviation",
        "wrist_deviation",
        "wrist_orientation",
        "non_finite_observation",
    )
    cfg.terminations = {
        name: TerminationTermCfg(func=tracking_termination, params={"reason": name})
        for name in reasons
    }
    cfg.terminations["time_out"] = TerminationTermCfg(
        func=tracking_termination, params={"reason": "time_out"}, time_out=True
    )
    cfg.rewards = {"tracking": RewardTermCfg(func=tracking_reward, weight=1.0)}
    cfg.commands = {"reference": TrackingReferenceCommandCfg()}
    cfg.events = {
        "reset_randomization": EventTermCfg(
            func=TrackingRandomizationEvent,
            params={"schedule": "reset"},
            mode="reset",
        ),
        "object_force": EventTermCfg(
            func=TrackingRandomizationEvent,
            params={"schedule": "step"},
            mode="step",
        ),
    }
    cfg.reset_owners = {
        "tracking": ResetOwnerCfg(
            func=TrackingResetOwner,
            command_name="reference",
            owns_command_reset=True,
            owns_action_reset=False,
            owns_observation_reset=False,
            owns_metric_reset=False,
        )
    }
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.recorders = {}
