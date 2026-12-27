"""The real tracking environment over fake UniLab managers, entities and state."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

import leanretarget.physics_retarget.tracking.terms.reset as reset
from leanretarget.physics_retarget.tracking.terms.episode_log import EpisodeLog
from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout
from leanretarget.physics_retarget.tracking.terms.manager import (
    TrackingActionTerm,
    TrackingResetOwner,
    tracking_reward,
    tracking_termination,
)


def _install_manager_stubs(task):
    class ActionManager:
        def process_public_action(self, actions):
            term = TrackingActionTerm.__new__(TrackingActionTerm)
            term._env = task
            term._raw_action = torch.zeros_like(actions)
            term._processed_action = torch.zeros_like(actions)
            task._control = torch.zeros_like(actions)
            task._test_action_term = term
            term.process_actions(actions)

        def apply_action(self):
            task._test_action_term.apply_actions()

    class ObservationManager:
        def reset(self, env_ids=None):
            # TrackingObservation.reset publishes the reset phase for every group.
            task._enter_reset_phase(env_ids)
            task._observation_cache = None

        def compute(self, update_history, env_ids=None):
            del update_history, env_ids
            context = task._observation_context
            if not context["buffer_updated"]:
                task._observation_buffer.update(**context["snapshot"])
                context["buffer_updated"] = True
            return task._observation(
                context["indices"],
                snapshot=context["snapshot"],
                episode_steps=context["episode_steps"],
                facts=context["facts"],
            )

    class TerminationManager:
        def __init__(self):
            self._term_dones = {}
            self.terminated = torch.zeros(task.num_envs, dtype=torch.bool)
            self.time_outs = torch.zeros_like(self.terminated)

        def compute(self):
            names = (
                "demo_end", "object_deviation", "object_orientation", "object_joint",
                "table_contact", "fingertip_deviation", "wrist_deviation", "wrist_orientation",
                "non_finite_observation", "time_out",
            )
            self._term_dones = {
                name: tracking_termination(task, name) for name in names
            }
            self.terminated = torch.stack([
                self._term_dones[name] for name in names[:-1]
            ]).any(dim=0)
            self.time_outs = self._term_dones["time_out"]

    task.action_manager = ActionManager()
    task.action_manager.reset = lambda env_ids=None: None
    task.observation_manager = ObservationManager()
    task.termination_manager = TerminationManager()
    task.reward_manager = SimpleNamespace(compute=lambda dt: tracking_reward(task))
    task.reward_manager.reset = lambda env_ids=None: None
    command = SimpleNamespace(reset_plan=None)
    task.command_manager = SimpleNamespace(
        compute=lambda dt: task._state.info.update(
            reference_index=task._tracking_step["indices"]
        ),
        reset=lambda env_ids: setattr(command, "reset_plan", task._build_reset_plan(env_ids)),
        get_term=lambda name: command,
    )
    task.event_manager = SimpleNamespace(
        apply=lambda mode, **kwargs: (
            task._apply_interval_wrench() if mode == "step" else None
        )
    )
    # The real reset owner stages the task's plan through the fake entities.
    task.reset_owner_manager = TrackingResetOwner.__new__(TrackingResetOwner)
    task.reset_owner_manager._env = task
    task._map_observations = lambda values: values


STATE_FIELDS = (
    "robot_q", "robot_dq", "object_q", "object_dq", "object_root_pose", "object_root_twist",
)


class FakeReader:
    """The task's read plan over the state the fake entities wrote."""

    def __init__(self, values):
        self.values = values
        self._using_values = False

    def invalidate(self):
        return

    def read(self):
        return self.values

    def fallback(self):
        defaults = {
            name: torch.zeros_like(value)
            for name, value in self.values.items() if name in STATE_FIELDS
        }
        defaults["object_root_pose"][..., 3] = 1.0
        return defaults

    @contextmanager
    def use_values(self, values):
        original = self.values
        self.values, self._using_values = values, True
        try:
            yield values
        finally:
            self.values, self._using_values = original, False

    def body_pose(self, names):
        return tuple(
            torch.stack([self.values[f"track_{field}_w_{name}"] for name in names], dim=1)
            for field in ("pos", "quat")
        )


class FakeEntity:
    """Records UniLab mask writes and lands the selected rows in the reader packet."""

    def __init__(self, values, name, joints, joint_keys):
        self.name, self.joint_names = name, ("joint",) * joints
        self.body_names = (name,)
        self._values, self._joint_keys = values, joint_keys

    def _write(self, key, table, mask):
        self._values[key][mask] = table[mask].to(self._values[key])

    def write_joint_state_to_sim_mask(self, joint_pos, joint_vel, mask):
        self._write(self._joint_keys[0], joint_pos, mask)
        self._write(self._joint_keys[1], joint_vel, mask)

    def write_root_state_tensor_to_sim(self, root_state, mask):
        self._write("object_root_pose", root_state[..., :7], mask)
        self._write("object_root_twist", root_state[..., 7:], mask)


def make_sampling_task(monkeypatch):
    """Four environments of a one-joint robot and one free object, without a simulator."""
    class Base:
        @property
        def backend(self):
            return self._backend

        def _reset_done_envs(self, *, done_active=False):
            self.on_reset()

        def step(self, actions):
            return self._state

        def reset(self, env_ids, *, seed=None):
            """UniLab's ManagerBasedRlEnv.reset order around the reset transaction."""
            self.event_manager.apply(
                mode="reset", env_ids=env_ids, global_env_step_count=self.step_counter
            )
            self.reset_owner_manager.reset_transaction(env_ids)
            for manager in (self.observation_manager, self.action_manager,
                            self.reward_manager, self.termination_manager):
                manager.reset(env_ids)
            self.reset_owner_manager.reset_committed(env_ids)
            self._state.obs = self._map_observations(
                self.observation_manager.compute(update_history=True, env_ids=env_ids)
            )
            return self._state.obs, self._state.info

        def _step_physics(self, ctrl):
            return self._backend.step_tensor(ctrl, self._cfg.sim_substeps)

        def export_training_state(self):
            return {"version": 1, "step_counter": self.step_counter}

        def import_training_state(self, state):
            if set(state) != {"version", "step_counter"}:
                raise ValueError("TorchEnv training state requires version and step_counter only")
            self.step_counter = state["step_counter"]

    for name, module in {
        "unilab": SimpleNamespace(),
        "unilab.base": SimpleNamespace(),
        "unilab.base.backend_factory": SimpleNamespace(
            create_backend=None,
            env_backend_kwargs=None,
        ),
        "unilab.base.base": SimpleNamespace(EnvCfg=object),
        "unilab.base.torch_env": SimpleNamespace(TorchEnv=Base, TorchEnvState=object),
        "unilab.base.scene": SimpleNamespace(SceneCfg=object),
        "unilab.base.entity": SimpleNamespace(EntityCfg=object, SceneTensorReadSpec=object),
        "unilab.envs": SimpleNamespace(),
        "unilab.envs.manager_based_rl_env": SimpleNamespace(
            ManagerBasedRlEnv=Base,
            ManagerBasedRlEnvCfg=object,
            make_manager_based_rl_env=None,
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    # Re-execute the env module under fake Manager bases, then restore the real module.
    env_name = "leanretarget.physics_retarget.tracking.env"
    parent = sys.modules["leanretarget.physics_retarget.tracking"]
    saved_env = sys.modules.pop(env_name, None)
    saved_attr = parent.__dict__.pop("env", None)
    try:
        cls = importlib.import_module(env_name).ReferenceTracking
    finally:
        if saved_env is not None:
            sys.modules[env_name] = saved_env
        else:
            sys.modules.pop(env_name, None)
        if saved_attr is not None:
            parent.env = saved_attr
    task = cls.__new__(cls)
    task._layout = JointLayout(("rad", "rad"))
    task._robot_q_rest = 0.0
    task.num_envs = 4
    task.device = torch.device("cpu")
    task.step_dt = 0.1
    task.step_counter = 0
    task._recovery_steps = 0
    task._roll_in = False
    task._roll_in_observation = False
    task._recovery_lengths = torch.zeros(4, dtype=torch.int64)
    task._recovery = None
    task._recovery_observation = False
    task._voc_schedule = None
    task._finger_openness = None
    task._recovery_wrench = task._disturbance_wrench = None
    task._force_body_names = []
    task._has_contact_sensors = False
    task._cfg = SimpleNamespace(
        mode="training", collector_horizon_steps=None, continue_after_failure=False
    )
    task._collect_training_episodes = True
    task._program = SimpleNamespace(frame_count=20, has_action_reference=False)
    task._lifecycle = reset.LifecycleOptions().to_mapping()
    task._lifecycle_rng = np.random.default_rng(7)
    task._start_sampler = reset.UniformStartSampler(20, task._lifecycle_rng, task_fps=2.0)
    task._reference_start_indices = torch.zeros(4, dtype=torch.int64)
    task._target_start_indices = task._reference_start_indices.clone()
    task._validation_reference_start = None
    task._initial_reset_pending = False
    task._check_reset_numerics = lambda *args: None
    task._tracking_failed = torch.zeros(4, dtype=torch.bool)
    task._training_episodes = torch.ones(4, dtype=torch.bool)
    task._full_sequence_probability = None
    task._full_sequence_episodes = torch.zeros(4, dtype=torch.bool)
    task._episode_log = EpisodeLog()
    task._randomization = SimpleNamespace(
        disturbance_terms=(), pulse_terms=(), disturbance_wrench=lambda body_pose: None,
    )
    task.reset_terminated = torch.zeros(4, dtype=torch.bool)
    task.reset_time_outs = torch.zeros(4, dtype=torch.bool)
    task.reset_buf = torch.zeros(4, dtype=torch.bool)
    task._state = SimpleNamespace(
        terminated=torch.ones(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        reward=torch.zeros(4),
        info={
            "steps": torch.ones(4, dtype=torch.int64),
            "tracking_reward": {
                "termination": {
                    name: torch.zeros(4, dtype=torch.bool)
                    for name in (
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
                }
            },
        },
    )
    task.on_reset = lambda: None
    # A one-joint robot and one free object suffice to inspect reference reset rows.
    values = {
        "robot_q": torch.zeros(4, 1), "robot_dq": torch.zeros(4, 1),
        "object_q": torch.zeros(4, 0), "object_dq": torch.zeros(4, 0),
        "object_root_pose": torch.tensor([0., 0., 1., 1., 0., 0., 0.]).repeat(4, 1),
        "object_root_twist": torch.zeros(4, 6),
    }
    task._reader = FakeReader(values)
    task._robot = FakeEntity(values, "robot", 1, ("robot_q", "robot_dq"))
    task._objects = (FakeEntity(values, "object", 0, ("object_q", "object_dq")),)
    task._supports = SimpleNamespace(name="supports", body_names=(), joint_names=())
    task._reference_state = lambda frames: {
        "robot_q": frames[:, None].float(),
        "robot_dq": -frames[:, None].float(),
        "object_q": torch.zeros(len(frames), 0),
        "object_dq": torch.zeros(len(frames), 0),
        "object_root_pose": torch.tensor([0, 0, 1, 1, 0, 0, 0], dtype=torch.float32).repeat(
            len(frames), 1
        ),
    }
    task._reference_object_twist = lambda frames: torch.zeros((len(frames), 6))
    task._reference_noise = False
    _install_manager_stubs(task)
    return task
