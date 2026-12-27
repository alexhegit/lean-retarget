from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.physics_retarget.tracking.terms.randomization import (
    NativeRandomization,
    contact_pair_friction,
    group_friction,
    phase_six_contract_from_profile,
)


class _FakeScene:
    """Per-environment model tables that the fake entities bind and write."""

    def __init__(self):
        self.tables = {
            # Geoms: robot, object, table. Bodies: two robot links, then the object.
            "geom_friction": torch.tensor([[[0.4, 0.01, 0.02]] * 3]).repeat(2, 1, 1),
            "body_mass": torch.tensor([[1.0, 2.0, 3.0]]).repeat(2, 1),
            "body_inertia": torch.tensor([[[1.0, 2.0, 3.0]] * 3]).repeat(2, 1, 1),
            "body_ipos": torch.zeros(2, 3, 3),
            "kp": torch.tensor([[10.0, 20.0]]).repeat(2, 1),
            "kd": torch.tensor([[1.0, 2.0]]).repeat(2, 1),
            "dof_damping": torch.tensor([[0.0, 0.5]]).repeat(2, 1),
            "dof_armature": torch.tensor([[0.0, 0.2]]).repeat(2, 1),
            "dof_frictionloss": torch.tensor([[0.0, 0.1]]).repeat(2, 1),
        }
        self.written = set()


class _FakeEntity:
    """The UniLab entity write surface over one column range of the scene tables."""

    def __init__(self, scene, name, *, bodies=(), body_column=0, joints=(), geom_column=None):
        self.name, self._scene = name, scene
        self.body_names, self.joint_names = tuple(bodies), tuple(joints)
        self._body_column, self._geom_column = body_column, geom_column
        self.geom_names = () if geom_column is None else (f"{name}_geom",)

    def find_bodies(self, names, preserve_order=False):
        assert preserve_order
        return np.asarray([self.body_names.index(name) for name in names], dtype=np.intp), names

    def find_joints(self, names, preserve_order=False):
        assert preserve_order
        return np.asarray([self.joint_names.index(name) for name in names], dtype=np.intp), names

    def _default(self, field, ids, offset=0):
        # A materialized pool reports live per-environment defaults.
        columns = np.asarray(ids, dtype=np.intp) + offset
        return self._scene.tables[field][:, columns].clone()

    def bind_geom_friction_write(self, ids, *, term_name):
        column = slice(self._geom_column, self._geom_column + 1)
        return ids, self._scene.tables["geom_friction"][:, column].clone()

    def bind_body_mass_write(self, ids, *, term_name):
        return ids, self._default("body_mass", ids, self._body_column)

    def bind_body_inertia_write(self, ids, *, term_name):
        return ids, self._default("body_inertia", ids, self._body_column)

    def bind_body_ipos_write(self, ids, *, term_name):
        return ids, self._default("body_ipos", ids, self._body_column)

    def bind_joint_damping_write(self, ids, *, term_name):
        return ids, self._default("dof_damping", ids)

    def bind_joint_armature_write(self, ids, *, term_name):
        return ids, self._default("dof_armature", ids)

    def bind_joint_frictionloss_write(self, ids, *, term_name):
        return ids, self._default("dof_frictionloss", ids)

    def bind_actuator_gain_write(self, ids, *, term_name):
        columns = np.arange(len(self.joint_names))
        return ids, self._default("kp", columns), self._default("kd", columns)

    def _write(self, field, values, rows, ids=None):
        if ids is None:
            self._scene.tables[field][rows] = values
        else:
            self._scene.tables[field][rows[:, None], ids] = values
        self._scene.written.add(field)

    def write_geom_friction_to_sim(self, values, ids, rows, *, term_name):
        self._write("geom_friction", values, rows, ids + self._geom_column)

    def write_body_mass_to_sim(self, values, ids, rows, *, term_name):
        self._write("body_mass", values, rows, ids + self._body_column)

    def write_body_inertia_to_sim(self, values, ids, rows, *, term_name):
        self._write("body_inertia", values, rows, ids + self._body_column)

    def write_body_ipos_to_sim(self, values, ids, rows, *, term_name):
        self._write("body_ipos", values, rows, ids + self._body_column)

    def write_joint_damping_to_sim(self, values, ids, rows, *, term_name):
        self._write("dof_damping", values, rows, ids)

    def write_joint_armature_to_sim(self, values, ids, rows, *, term_name):
        self._write("dof_armature", values, rows, ids)

    def write_joint_frictionloss_to_sim(self, values, ids, rows, *, term_name):
        self._write("dof_frictionloss", values, rows, ids)

    def write_actuator_gains_to_sim(self, kp, kd, ids, rows, *, term_name):
        self._write("kp", kp, rows)
        self._write("kd", kd, rows)


def _stage_reset(randomization, rows, step):
    """Capture entity writes while retaining prior committed rows between resets."""
    scene = randomization._robot._scene
    scene.written.clear()
    rows = torch.tensor(rows, dtype=torch.int64)
    before = {key: value.clone() for key, value in scene.tables.items()}
    randomization.stage_reset(rows, step)
    remaining = torch.ones(2, dtype=torch.bool)
    remaining[rows] = False
    for key, value in scene.tables.items():
        assert torch.equal(value[remaining], before[key][remaining])
    if not scene.written:
        return None
    return SimpleNamespace(
        **{
            key: value[rows].numpy().copy() if key in scene.written else None
            for key, value in scene.tables.items()
        }
    )


def _contract(*, enabled: bool, lifted: bool = False) -> dict[str, object]:
    physics = {
        "material": {
            "enabled": enabled,
            "hand_object": {
                "sliding_range": [1.25, 1.25],
                "torsional_range": [0.8, 0.8],
                "rolling_range": [1.1, 1.1],
            },
            "object_table": {
                "sliding_range": [0.75, 0.75],
                "torsional_range": [0.6, 0.6],
                "rolling_range": [1.4, 1.4],
            },
        },
        "object_mass": {
            "enabled": enabled, "scale_range": [0.8, 0.8], "inertia_scale_range": [1.5, 1.5],
        },
        "object_com": {
            "enabled": enabled,
            "half_range_m": [0.01, 0.02, 0.03],
            "relative_half_range": 0.05,
            "max_half_range_m": 0.01,
        },
        "actuator_gains": {
            "enabled": enabled,
            "stiffness_scale_range": [1.1, 1.1],
            "dampratio_scale_range": [0.9, 0.9],
        },
    }
    physics.update(
        {
            "joint_damping": {"enabled": enabled, "groups": ["hand"], "scale_range": [1.2, 1.2]},
            "joint_armature": {"enabled": enabled, "groups": ["hand"], "scale_range": [1.3, 1.3]},
            "joint_frictionloss": {
                "enabled": enabled, "groups": ["hand"], "scale_range": [1.1, 1.1],
            },
            "object_force": {
                "enabled": enabled,
                "only_when_lifted": lifted,
                "body_name": None,
                "interval_s": [1.0, 1.0],
                "duration_steps": 1,
                "linear_acceleration": {"std_g": 0.5, "max_g": 1.0},
                "angular_acceleration": {"std_rad_s2": 15.0, "max_rad_s2": 30.0},
            },
        }
    )
    for name, options in physics.items():
        options["schedule"] = "step" if name == "object_force" else "reset"
    return {"domain_randomization": physics}


def _body_pose():
    return torch.zeros(2, 1, 3), torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * 2)


def _randomization(
    contract=None, *, enabled: bool = True, mode: str = "training", lifted: bool = False,
    playback_disturbance=None,
) -> NativeRandomization:
    scene = _FakeScene()
    return NativeRandomization(
        contract or _contract(enabled=enabled, lifted=lifted),
        num_envs=2,
        control_dt=0.5,
        device="cpu",
        robot=_FakeEntity(scene, "robot", joints=("wrist", "hand"), geom_column=0),
        objects=(_FakeEntity(scene, "object", bodies=("tool",), body_column=2, geom_column=1),),
        supports=_FakeEntity(scene, "table", geom_column=2),
        object_body_names=("tool",),
        object_body_groups=(("tool",),),
        joint_groups={"wrist": (), "hand": ("wrist", "hand")},
        body_iquat=np.asarray([[1.0, 0.0, 0.0, 0.0]]),
        dof_armature=np.asarray([0.0, 0.2]),
        dof_inertia=np.asarray([1.0, 2.0]),
        actuator_dof_ids=np.asarray([0, 1]),
        object_body_extents=np.asarray([[0.1, 0.2, 0.3]]),
        mode=mode,
        rng=np.random.default_rng(4),
        playback_disturbance=playback_disturbance,
    )


@pytest.mark.parametrize("unsupported", ["body_ipos", "body_force"])
def test_recipe_rejects_unsupported_randomization_terms(unsupported):
    class Capabilities:
        def get_unsupported_reset_terms(self, terms):
            return set(terms) & {unsupported}

        def get_unsupported_interval_terms(self, terms):
            return set(terms) & {unsupported}

    with pytest.raises(NotImplementedError, match=unsupported):
        _randomization(enabled=True).validate(Capabilities())


@pytest.mark.parametrize("mode", ["evaluation", "playback_final"])
def test_nominal_modes_neither_request_nor_apply_randomization(mode):
    class Capabilities:
        def get_unsupported_reset_terms(self, terms):
            assert terms == frozenset()
            return set()

        def get_unsupported_interval_terms(self, terms):
            raise AssertionError("nominal playback must not request interval disturbances")

    randomization = _randomization(enabled=True, mode=mode)
    randomization.validate(Capabilities())
    assert _stage_reset(randomization, [0, 1], step=130_000) is None
    assert randomization.interval_wrench(170_000) is None


def test_unknown_randomization_terms_are_rejected() -> None:
    contract = _contract(enabled=True)["domain_randomization"]
    with pytest.raises(ValueError, match="domain randomization fields changed"):
        phase_six_contract_from_profile({"domain_randomization": {**contract, "wind": {}}})


def test_reset_randomization_scales_mass_and_inertia_without_accumulation() -> None:
    randomization = _randomization(enabled=True)

    first = _stage_reset(randomization, [0], step=0)
    second = _stage_reset(randomization, [0], step=120_000)
    _stage_reset(randomization, [1], step=0)  # Leaves the row of environment 0 alone.

    np.testing.assert_allclose(first.body_mass, [[1.0, 2.0, 2.4]])
    # Inertia follows the mass multiplier, then its own independent multiplier.
    np.testing.assert_allclose(
        first.body_inertia,
        [[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.2, 2.4, 3.6]]],
    )
    assert np.all(np.abs(first.body_ipos[:, 2]) <= np.array([0.01, 0.02, 0.03]))
    # robot = hand-object pair, table = object-table pair, object = their minimum.
    np.testing.assert_allclose(
        first.geom_friction,
        [[[0.5, 0.008, 0.022], [0.3, 0.006, 0.022], [0.3, 0.006, 0.028]]],
        rtol=1e-6,
    )
    np.testing.assert_allclose(first.geom_friction, second.geom_friction)
    np.testing.assert_allclose(first.kp, [[11.0, 22.0]])
    np.testing.assert_allclose(first.kd, [[0.9 * np.sqrt(1.1), 1.8 * np.sqrt(1.1 * 1.03)]])
    np.testing.assert_allclose(first.dof_damping, [[0.0, 0.6]])
    np.testing.assert_allclose(first.dof_armature, [[0.0, 0.26]])
    np.testing.assert_allclose(first.dof_frictionloss, [[0.0, 0.11]])
    np.testing.assert_allclose(first.dof_frictionloss, second.dof_frictionloss)
    np.testing.assert_allclose(first.body_mass, second.body_mass)
    np.testing.assert_allclose(first.body_inertia, second.body_inertia)


def test_disabled_training_randomization_is_a_nominal_no_op() -> None:
    randomization = _randomization(enabled=False)

    assert _stage_reset(randomization, [0, 1], step=0) is None
    assert randomization.interval_wrench(170_000) is None


def test_wrenches_use_actual_mass_inertia_and_reset_timers() -> None:
    randomization = _randomization(enabled=True)
    _stage_reset(randomization, [0, 1], step=0)
    assert not randomization.interval_wrench(0, _body_pose).any()
    wrench = randomization.interval_wrench(2, _body_pose)
    assert wrench.shape == (2, 1, 6)
    assert torch.all(wrench[..., :3].norm(dim=-1) <= 3 * 0.8 * 9.81)
    assert torch.all((wrench[..., 3:] / torch.tensor([1.2, 2.4, 3.6])).norm(dim=-1) <= 30)
    assert wrench[..., :3].any() and wrench[..., 3:].any()
    assert not randomization.interval_wrench(3, _body_pose).any()
    _stage_reset(randomization, [0], step=4)
    wrench = randomization.interval_wrench(5, _body_pose)
    assert not wrench[0].any() and wrench[1, :, :3].any() and wrench[1, :, 3:].any()


def test_contact_pair_friction_makes_each_pair_maximum_its_sample() -> None:
    """MuJoCo's max rule must reproduce both independently sampled pair values."""
    generator = torch.Generator().manual_seed(0)
    robot, object_, table = (torch.rand(3, generator=generator) + 0.1 for _ in range(3))
    hand_object, object_table = (
        torch.rand((1000, 3), generator=generator) * 1.5 + 0.5 for _ in range(2)
    )

    robot_values, object_values, table_values = contact_pair_friction(
        robot, object_, table, hand_object, object_table
    )

    torch.testing.assert_close(
        torch.maximum(robot_values, object_values), torch.maximum(robot, object_) * hand_object
    )
    torch.testing.assert_close(
        torch.maximum(object_values, table_values), torch.maximum(object_, table) * object_table
    )
    # Unit multipliers reproduce the grouped nominal values (hand 1.0, object 0.5, table 0.5).
    nominal = contact_pair_friction(
        torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([0.5]),
        torch.ones(1), torch.ones(1),
    )
    assert [float(value) for value in nominal] == [1.0, 0.5, 0.5]


def test_pair_friction_rejects_mixed_nominal_groups() -> None:
    friction = np.asarray([[1.0, 0.005, 0.0001], [0.5, 0.005, 0.0001]])
    with pytest.raises(ValueError, match="robot geoms have different nominal friction"):
        group_friction(friction, np.asarray([0, 1]), "robot")
    np.testing.assert_allclose(group_friction(friction, np.asarray([1]), "object"), friction[1])


def test_log_uniform_halving_and_doubling_are_equally_likely() -> None:
    samples = _randomization(enabled=True)._log_uniform([0.5, 2.0], (200_000,))
    assert samples.min() >= 0.5 and samples.max() <= 2.0
    assert abs(np.mean(samples < 1.0) - 0.5) < 0.01
    assert abs(np.mean(np.log(samples))) < 0.01


def test_lift_gate_skips_supported_pulses_without_moving_the_clock() -> None:
    randomization = _randomization(enabled=True, lifted=True)
    _stage_reset(randomization, [0, 1], step=0)

    with pytest.raises(ValueError, match="only_when_lifted"):
        randomization.interval_wrench(2, _body_pose)
    calls = []

    def supported():
        calls.append(True)
        return torch.tensor([[True], [False]])

    randomization._next_force[:] = 2
    wrench = randomization.interval_wrench(2, _body_pose, supported)
    assert len(calls) == 1
    assert not wrench[0].any() and wrench[1, :, :3].any() and wrench[1, :, 3:].any()
    # Both rows keep the same pulse schedule; the skipped one is not deferred.
    assert randomization._next_force.tolist() == [5, 5]
    assert not randomization.interval_wrench(3, _body_pose, supported).any()
    assert len(calls) == 1


def test_ungated_disturbance_never_queries_support_contacts() -> None:
    randomization = _randomization(enabled=True, lifted=False)
    _stage_reset(randomization, [0, 1], step=0)

    def supported():
        raise AssertionError("support contacts are only read by the lift gate")

    assert randomization.interval_wrench(2, _body_pose, supported).any()


def test_held_disturbance_accelerates_the_whole_object_in_training_and_given_playback():
    contract = _contract(enabled=False)
    contract["domain_randomization"]["object_disturbance"] = {
        "enabled": True, "schedule": "step",
        "linear_acceleration_std_m_s2": 0.2, "angular_acceleration_std_rad_s2": 0.6,
    }
    contract = phase_six_contract_from_profile(contract)
    training = _randomization(contract)
    assert training.pulse_terms == () and training.masked_reset_supported
    training.seed_disturbance(3)
    wrench = torch.stack([training.disturbance_wrench(_body_pose) for _ in range(5000)])
    mass = training._object_nominal["body_mass"][0]
    inertia = training._object_nominal["body_inertia"][0]
    torch.testing.assert_close(
        wrench.std(dim=(0, 1))[0], torch.cat((0.2 * mass.expand(3), 0.6 * inertia)),
        rtol=0.03, atol=0,
    )
    training.seed_disturbance(3)
    torch.testing.assert_close(training.disturbance_wrench(_body_pose), wrench[0])
    # Playback ignores the recipe and applies only the amplitudes it is given.
    playback = _randomization(contract, mode="playback_final")
    assert playback.disturbance_wrench(_body_pose) is None
    half = {"linear_acceleration_std_m_s2": 0.1, "angular_acceleration_std_rad_s2": 0.3}
    playback = _randomization(contract, mode="playback_final", playback_disturbance=half)
    playback.seed_disturbance(3)
    torch.testing.assert_close(playback.disturbance_wrench(_body_pose), wrench[0] / 2)
