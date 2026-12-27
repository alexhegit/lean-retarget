"""FlashCHORD contact reward: kernels, sensors and the disabled path."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("warp")

from leanretarget.physics_retarget.tracking.method_options import reward_contract_from_options
from leanretarget.physics_retarget.tracking.terms.flashchord_contact import (
    FLASHCHORD_SHARPA_LINKS,
    FlashChordContactObjective,
    FlashChordContactProgram,
    append_flashchord_contact_sensors,
    resolve_link_bodies,
)
from leanretarget.physics_retarget.tracking.terms.flashchord_wrench import (
    WrenchSupport,
    contact_objectives,
    friction_cone_angles,
    sample_wrench_basis,
)
from leanretarget.physics_retarget.tracking.terms.reward import (
    FlashChordContactConfig,
    reward_extensions_from_mapping,
)
from leanretarget.physics_retarget.tracking.terms.tensor_reward import compute_tracking_reward
from tests.fixtures.rl_tracking_config import resolved_options

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _support_oracle(pos, direction, basis, rc, mu, edges):
    """NumPy FlashCHORD support: (N, H, P, L, 3) contacts -> (N, H, P, K)."""
    cos_t, sin_t = friction_cone_angles(edges)
    rows, hands, parts, links, _ = pos.shape
    out = np.zeros((rows, hands, parts, basis.shape[1]))
    for index in np.ndindex(rows, hands, parts):
        p = index[2]
        wrenches = []
        for link in range(links):
            n = direction[index][link]
            if np.linalg.norm(n) <= 1e-3:
                continue
            n = n / np.linalg.norm(n)
            sign = 1.0 if n[2] >= 0 else -1.0
            a = -1.0 / (sign + n[2])
            b = n[0] * n[1] * a
            t1 = np.array([1 + sign * n[0] ** 2 * a, sign * b, -sign * n[0]])
            t2 = np.array([b, sign + n[1] ** 2 * a, -n[1]])
            t1, t2 = t1 / np.linalg.norm(t1), t2 / np.linalg.norm(t2)
            rays = [n + mu * (c * t1 + s * t2) for c, s in zip(cos_t, sin_t)]
            for f in [ray / np.linalg.norm(ray) for ray in rays] + [n]:
                wrenches.append(np.concatenate([f, np.cross(pos[index][link], f) / rc[p]]))
        if wrenches:
            out[index] = np.maximum((basis[p] @ np.asarray(wrenches).T).max(axis=1), 0.0)
    return out


def _objectives_oracle(cmd, cur, tolerance, var):
    active_cmd, active_cur = cmd > 1e-3, cur > 1e-3
    rows, hands, parts, basis = cmd.shape
    support, missed, unintended = np.zeros(rows), np.zeros(rows), np.zeros(rows)
    for w in range(rows):
        s_hands, m_hands, s_n, m_n = 0.0, 0.0, 0, 0
        for h in range(hands):
            s_body, m_body, n_body = 0.0, 0.0, 0
            bad, cont, inactive = 0.0, 0.0, 0
            for b in range(parts):
                c, u = cmd[w, h, b], cur[w, h, b]
                on = active_cmd[w, h, b]
                if on.any():
                    both = on & active_cur[w, h, b]
                    loss = (
                        np.maximum((1 - tolerance) * c - u, 0) ** 2
                        + np.maximum(u - (1 + tolerance) * c, 0) ** 2
                    )
                    s_body += np.exp(-loss[both] / var).sum() / on.sum()
                    m_body += (on & ~active_cur[w, h, b]).sum() / on.sum()
                    n_body += 1
                else:
                    inactive += 1
                    cont += (np.maximum(u, 0) ** 2).sum() / basis
                    bad += float(active_cur[w, h, b].any())
            if n_body:
                s_hands += s_body / n_body
                m_hands += m_body / n_body
                s_n += 1
                m_n += 1
            unintended[w] += bad / parts + cont / max(inactive, 1e-6)
        support[w] = s_hands / s_n if s_n else 0.0
        missed[w] = m_hands / m_n if m_n else 0.0
    return support, missed, unintended


def test_wrench_kernels_match_numpy_oracle():
    rng = np.random.default_rng(3)
    rows, hands, parts, links, basis_count = 3, 2, 2, 5, 64
    radius = np.array([0.08, 0.12], np.float32)
    pos = rng.normal(scale=0.05, size=(rows, hands, parts, links, 3)).astype(np.float32)
    direction = rng.normal(size=pos.shape).astype(np.float32)
    direction[rng.random(pos.shape[:-1]) < 0.4] = 0.0  # inactive slots
    direction[0, 1] = 0.0  # one hand with no contact at all
    wrench = WrenchSupport(radius, basis_count, 8, 0.1, 0, DEVICE)
    current = wrench.support(
        torch.as_tensor(pos, device=DEVICE), torch.as_tensor(direction, device=DEVICE)
    )
    basis = np.stack([sample_wrench_basis(basis_count, 1.0, part) for part in range(parts)])
    expected = _support_oracle(pos, direction, basis, radius, 0.1, 8)
    np.testing.assert_allclose(current.cpu().numpy(), expected, atol=2e-5)

    reference = np.where(rng.random(expected.shape) < 0.5, expected * 1.05, 0.0)
    reference[1, 0, 1] = 0.0  # part the reference does not touch
    terms = contact_objectives(
        torch.as_tensor(reference, dtype=torch.float32, device=DEVICE), current, 0.1, 0.1
    )
    oracles = _objectives_oracle(reference, current.cpu().numpy(), 0.1, 0.1)
    for actual, oracle in zip(terms, oracles):
        np.testing.assert_allclose(actual.cpu().numpy(), oracle, rtol=1e-4, atol=1e-5)
    support, missed, unintended = contact_objectives(
        torch.as_tensor(reference, dtype=torch.float32, device=DEVICE), current, 0.1, 0.1,
        enabled=(False, True, False),
    )
    assert support is None and unintended is None
    torch.testing.assert_close(missed, terms[1])


def test_link_bodies_fold_jointless_children_with_geoms():
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    for name in FLASHCHORD_SHARPA_LINKS:
        body = ET.SubElement(world, "body", {"name": f"right_{name}"})
        ET.SubElement(body, "joint", {"name": f"j_{name}"})
        ET.SubElement(body, "geom", {"type": "sphere", "size": "0.01"})
    dp = root.find(".//body[@name='right_index_DP']")
    pad = ET.SubElement(dp, "body", {"name": "right_index_elastomer"})
    ET.SubElement(pad, "geom", {"type": "sphere", "size": "0.01"})
    ET.SubElement(pad, "body", {"name": "right_index_fingertip"})  # no geom: no contacts
    moving = ET.SubElement(pad, "body", {"name": "right_index_moving"})
    ET.SubElement(moving, "joint", {"name": "j_moving"})
    ET.SubElement(moving, "geom", {"type": "sphere", "size": "0.01"})
    links = resolve_link_bodies(root, ("right",))[0]
    assert links[FLASHCHORD_SHARPA_LINKS.index("index_DP")] == [
        "right_index_DP", "right_index_elastomer",
    ]
    assert links[0] == ["right_hand_C_MC"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UniSim body-pair contacts need MJWarp")
def test_sensors_give_force_on_object_in_part_frame(tmp_path):
    """A sphere link resting on a 90-degree-yawed box: force points into the box."""
    pytest.importorskip("mujoco_warp")
    from unisim.factory import create_backend
    from unisim.scene import SceneCfg

    root = ET.fromstring(
        '<mujoco><option timestep="0.002"/><worldbody>'
        '<geom type="plane" size="1 1 0.1"/>'
        '<body name="box" pos="0 0 0.05" quat="0.70710678 0 0 0.70710678"><freejoint/>'
        '<geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>'
        "</worldbody></mujoco>"
    )
    world = root.find("worldbody")
    for index, name in enumerate(FLASHCHORD_SHARPA_LINKS):
        if name == "index_DP":
            body = ET.SubElement(world, "body", {"name": f"right_{name}", "pos": "0.01 0 0.12"})
            ET.SubElement(body, "freejoint")
            ET.SubElement(body, "geom", {"type": "sphere", "size": "0.02", "mass": "2"})
        else:
            body = ET.SubElement(world, "body", {"name": f"right_{name}", "pos": f"1 {index} 1"})
            ET.SubElement(body, "geom", {"type": "sphere", "size": "0.01", "contype": "0"})
    bindings = append_flashchord_contact_sensors(
        root, hand_sides=("right",), part_names=("box",), part_bodies={"box": "box"}
    )
    scene = tmp_path / "scene.xml"
    ET.ElementTree(root).write(scene)
    backend = create_backend("mjwarp", SceneCfg(model_file=str(scene)), num_envs=1, sim_dt=0.002)
    program = FlashChordContactProgram(
        ("right",), ("box",), ("box",),
        np.zeros((1, 1, 16, 3), np.float32), np.zeros((1, 1, 16, 3), np.float32),
        np.zeros((1, 1, 16), np.int32), np.array([0.087], np.float32), tuple(bindings),
    )
    qpos = backend.get_state_views(("qpos",), "cuda")["qpos"]
    reader = SimpleNamespace(body_pose=lambda names: (qpos[:, None, :3], qpos[:, None, 3:7]))
    objective = FlashChordContactObjective(
        program, FlashChordContactConfig(), backend, reader, 1, "cuda"
    )
    for _ in range(400):
        backend.step_tensor(torch.zeros((1, 0), device="cuda"), 1)
    qpos = backend.get_state_views(("qpos",), "cuda")["qpos"]
    position, direction = (value.cpu() for value in objective.contacts())
    links = len(FLASHCHORD_SHARPA_LINKS)
    assert position.shape == (1, 1, 1, links, 3)
    slot = FLASHCHORD_SHARPA_LINKS.index("index_DP")
    active = torch.linalg.vector_norm(direction[0, 0, 0], dim=-1) > 0
    assert active.tolist() == [index == slot for index in range(links)]
    # Box yawed +90 deg: world +x is local -y; world -z (into the box) stays local -z.
    np.testing.assert_allclose(direction[0, 0, 0, slot], [0, 0, -1], atol=1e-3)
    np.testing.assert_allclose(position[0, 0, 0, slot], [0, -0.01, 0.05], atol=3e-3)


def test_disabled_block_leaves_reward_contract_unchanged():
    reward = resolved_options()["task"]["reward"]
    terms = reward["terms"]
    del terms["contact_flashchord"]  # as saved before the term existed
    baseline = reward_contract_from_options(reward)
    terms["contact_flashchord"] = {"enabled": False}
    assert reward_contract_from_options(reward) == baseline
    assert reward_extensions_from_mapping(
        {"contact": baseline["contact"]}
    ).contact_flashchord is None
    terms["contact_flashchord"] = {"enabled": True, "unintended_contact": {"weight": -3.0}}
    contract = reward_contract_from_options(reward)
    config = reward_extensions_from_mapping({"contact": contract["contact"]}).contact_flashchord
    assert config == FlashChordContactConfig(unintended_contact_weight=-3.0)


def test_enabled_terms_add_signed_weighted_sum(native_reward_weights):
    inputs = dict(
        keypoint_residuals=np.zeros((2, 1, 3)),
        object_joint_error_rad=np.zeros((2, 1)),
        object_orientation_error_rad=np.zeros((2, 2)),
        object_linear_velocity_error=np.zeros((2, 3)),
        object_angular_velocity_error=np.zeros((2, 3)),
        raw_action=np.zeros((2, 2)),
        failed=np.zeros(2, bool),
    )
    inputs = {name: torch.as_tensor(value) for name, value in inputs.items()}
    inputs["weights"] = native_reward_weights
    baseline = compute_tracking_reward(**inputs)
    assert baseline.contact_flashchord_wrench_support is None
    extensions = reward_extensions_from_mapping({"contact": {"flashchord": {"enabled": True}}})
    result = compute_tracking_reward(
        **inputs,
        reward_extensions=extensions,
        flashchord_wrench_support=torch.tensor([0.5, 1.0]),
        flashchord_missed_contact=torch.tensor([0.25, 0.0]),
        flashchord_unintended_contact=torch.tensor([0.0, 1.5]),
    )
    np.testing.assert_allclose(
        (result.total - baseline.total).numpy(),
        [10 * 0.5 - 0.25, 10 * 1.0 - 10 * 1.5],
        rtol=1e-6,
    )
