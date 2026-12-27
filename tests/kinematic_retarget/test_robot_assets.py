"""Robot asset boundaries, with synthetic files for ordinary unit tests."""

from copy import deepcopy

import pytest

from leanretarget.kinematic_retarget import build_configured_robot_asset
from leanretarget.kinematic_retarget.robot_assets import _directory_fingerprint


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    """Keep fingerprint/path tests independent of installed robot packages."""
    from leanretarget.kinematic_retarget import robot_assets

    root = tmp_path / "assets"
    root.mkdir()
    (root / "robot.xml").write_text("<mujoco/>")
    (root / "robot.urdf").write_text('<robot name="fixture"/>')
    monkeypatch.setattr(robot_assets, "files", lambda package: tmp_path)
    semantics = dict(
        frame="robot_base", length_unit="m", angle_unit="rad",
        quaternion_convention="wxyz", joint_names=["base_x", "finger"],
        link_names=["palm", "tip"], tracking_frame_type="body",
    )
    common = dict(
        package="fixture", asset_directory="assets", version="1",
        consumers=["kinematic", "visualization"], semantics=semantics,
    )
    return dict(
        name="fixture", embodiment="right_hand", legacy_representation="mjcf",
        representations={
            "mjcf": dict(common, file="robot.xml", format="mjcf"),
            "urdf": dict(
                deepcopy(common), entries={"right_hand": "robot.urdf"}, format="urdf"
            ),
        },
        components={"right_hand": dict(
            hand_side="right", joint_names=["base_x", "finger"], joint_units=["m", "rad"],
            wrist_site="palm", landmark_sites={"index_tip": "tip"},
            finger_joint_groups={"index": ["finger"]}, rest_joint_positions={"finger": 0.1},
        )},
    )


def test_asset_configuration_round_trip_and_semantic_identity(configuration):
    asset = build_configured_robot_asset(configuration)
    restored = build_configured_robot_asset(asset.configuration)
    assert restored.asset_fingerprint == asset.asset_fingerprint
    assert restored.components["right_hand"].rest_joint_positions == {"finger": 0.1}
    changed = deepcopy(configuration)
    changed["components"]["right_hand"]["wrist_position_offset_xyz"] = [0.01, 0, 0]
    assert build_configured_robot_asset(changed).asset_fingerprint != asset.asset_fingerprint
    changed = deepcopy(configuration)
    changed["components"]["right_hand"]["rest_joint_positions"]["finger"] = 0.2
    assert build_configured_robot_asset(changed).asset_fingerprint != asset.asset_fingerprint


def test_joint_limit_overrides_round_trip_and_preserve_empty_identity(configuration):
    original = build_configured_robot_asset(configuration)
    hand = configuration["components"]["right_hand"]
    hand["joint_limit_overrides"] = {}
    assert (
        build_configured_robot_asset(configuration).asset_fingerprint == original.asset_fingerprint
    )
    hand["joint_limit_overrides"] = {"finger": {"lower": 0.0, "upper": 0.5}}
    restricted = build_configured_robot_asset(configuration)
    restored = build_configured_robot_asset(restricted.configuration)
    assert restored.components["right_hand"].joint_limit_overrides == hand["joint_limit_overrides"]
    assert restored.asset_fingerprint == restricted.asset_fingerprint
    assert restricted.asset_fingerprint != original.asset_fingerprint


@pytest.mark.parametrize("representation", ["mjcf", "urdf"])
def test_builder_rejects_model_path_traversal(configuration, representation):
    model = configuration["representations"][representation]
    if "file" in model:
        model["file"] = "../outside.xml"
    else:
        model["entries"]["right_hand"] = "../outside.urdf"
    with pytest.raises(ValueError, match="relative path"):
        build_configured_robot_asset(configuration)


def test_fingerprint_rejects_symlinks_and_lfs_pointers(tmp_path):
    pointer = tmp_path / "mesh.stl"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "0" * 64 + "\nsize 1\n"
    )
    with pytest.raises(ValueError, match="unresolved Git-LFS pointer"):
        _directory_fingerprint(tmp_path)
    pointer.unlink()
    target = tmp_path / "target.stl"
    target.write_text("solid mesh\nendsolid mesh\n")
    (tmp_path / "alias.stl").symlink_to(target.name)
    with pytest.raises(ValueError, match="must not contain symlinks"):
        _directory_fingerprint(tmp_path)


def test_fingerprint_covers_unselected_representation_semantics(configuration):
    original = build_configured_robot_asset(configuration)
    configuration["representations"]["urdf"]["semantics"]["test_calibration"] = "changed"
    changed = build_configured_robot_asset(configuration)
    assert changed.asset_fingerprint != original.asset_fingerprint
    assert (changed.representations["urdf"].representation_fingerprint
            != original.representations["urdf"].representation_fingerprint)
    assert (changed.representations["mjcf"].representation_fingerprint
            == original.representations["mjcf"].representation_fingerprint)


def test_representation_semantics_must_cover_components(configuration):
    configuration["representations"]["urdf"]["semantics"]["joint_names"] = ["finger"]
    with pytest.raises(ValueError, match="exactly cover robot components"):
        build_configured_robot_asset(configuration)


def test_normalization_saved_without_changing_physical_identity(configuration):
    original = build_configured_robot_asset(configuration)
    configuration["normalization"] = {"joint_scale": {"default_by_unit": {"rad": 0.5, "m": 0.05}}}
    scaled = build_configured_robot_asset(configuration)
    restored = build_configured_robot_asset(scaled.configuration)
    assert scaled.configuration["normalization"] == configuration["normalization"]
    assert restored.asset_fingerprint == scaled.asset_fingerprint == original.asset_fingerprint
    assert "normalization" not in original.configuration


def test_authored_downstream_joint_scales_are_not_saved(configuration):
    original = build_configured_robot_asset(configuration)
    ik = {"default_by_unit": {"m": 0.05, "rad": 1.0}}
    # Downstream stages validate their own scales; the IK stage needs none of them.
    configuration["joint_scales"] = {
        "kinematic_retarget": ik,
        "action_retarget_acceleration": {"default_by_unit": {"typo": 0.1}},
    }
    scaled = build_configured_robot_asset(configuration)
    assert scaled.configuration["joint_scales"] == {"kinematic_retarget": ik}
    assert "normalization" not in scaled.configuration
    assert scaled.asset_fingerprint == original.asset_fingerprint
    restored = build_configured_robot_asset(scaled.configuration)
    assert restored.configuration == scaled.configuration


def test_named_joint_scales_use_canonical_units_and_consumer_order():
    from types import SimpleNamespace

    from leanretarget.kinematic_retarget.robot_assets import resolve_joint_position_scales

    components = {
        "arm": SimpleNamespace(joint_names=("a", "b", "c"), joint_units=("rad", "m", "rad"))
    }
    config = {
        "joint_scale": {"default_by_unit": {"rad": 0.5, "m": 0.05}, "joint_overrides": {"c": 0.3}}
    }
    assert resolve_joint_position_scales(
        config, components, ("c", "a", "b"), ("rad", "rad", "m")
    ) == [0.3, 0.5, 0.05]
    assert resolve_joint_position_scales(config, components, ("a",), ("rad",)) == [0.5]
    for value in (True, 0, float("nan")):
        bad = deepcopy(config)
        bad["joint_scale"]["joint_overrides"]["c"] = value
        with pytest.raises(ValueError, match="positive and finite"):
            resolve_joint_position_scales(bad, components, ("a",), ("rad",))
    bad = deepcopy(config)
    bad["joint_scale"]["joint_overrides"]["typo"] = 0.3
    with pytest.raises(ValueError, match="unknown"):
        resolve_joint_position_scales(bad, components, (), ())
    with pytest.raises(ValueError, match="mismatch"):
        resolve_joint_position_scales(config, components, ("b",), ("rad",))
    with pytest.raises(ValueError, match="missing"):
        resolve_joint_position_scales({"joint_scale": {}}, components, ("a",), ("rad",))
    with pytest.raises(ValueError, match="m/rad"):
        resolve_joint_position_scales(
            {"joint_scale": {"default_by_unit": {"deg": 1}}}, components, (), ()
        )


def test_grouped_scale_arm_gives_only_the_keys_its_joints_use():
    from types import SimpleNamespace

    from leanretarget.kinematic_retarget.robot_assets import resolve_dof_scales

    components = {
        "hand": SimpleNamespace(joint_names=("j1", "j2", "f"), joint_units=("rad", "rad", "rad"))
    }
    hinge_arm = {"joint_scale": {"arm": {"rotation": 3.0}, "fingers": 1.0,
                                 "joint_overrides": {"j1": 0.9}}}
    assert resolve_dof_scales(
        hinge_arm, components, ("j1", "j2", "f"), ("rad",) * 3, arm_joints={"j1", "j2"}
    ) == [0.9, 3.0, 1.0]
    slide = {"hand": SimpleNamespace(joint_names=("x",), joint_units=("m",))}
    with pytest.raises(ValueError, match="needs translation for joint x"):
        resolve_dof_scales(
            {"joint_scale": {"arm": {"rotation": 3.0}, "fingers": 1.0}},
            slide, ("x",), ("m",), arm_joints={"x"},
        )
    with pytest.raises(ValueError, match="translation and/or rotation"):
        resolve_dof_scales(
            {"joint_scale": {"arm": {}, "fingers": 1.0}}, components, (), ()
        )
