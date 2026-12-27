"""Physics task orchestration for method-owned UniLab execution."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import leanretarget.commands.rl_train as task_module
from leanretarget.artifacts import load_robot_kinematic_reference_artifact
from tests.artifacts.test_physics_retarget_artifact import _reference_artifact

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "conf"


@pytest.mark.parametrize("write_fails", [False, True])
def test_task_dispatches_native_method_and_releases_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_fails: bool
) -> None:
    reference_path = _reference_artifact(tmp_path / "artifacts")
    loaded = load_robot_kinematic_reference_artifact(reference_path)
    loaded = replace(loaded, reference=replace(loaded.reference, provenance=replace(
        loaded.reference.provenance, configuration={"robot_configuration": {"name": "test_robot"}}
    )))
    monkeypatch.setattr(task_module, "load_robot_kinematic_reference_artifact", lambda path: loaded)
    monkeypatch.setattr(task_module, "build_configured_robot_asset", lambda config: object())
    monkeypatch.setattr(task_module, "_bind_rl_normalization", lambda config, asset, rid: asset)
    product = SimpleNamespace(
        controller=SimpleNamespace(controller_type="feedforward"), product_id="test-product"
    )
    requests = []
    released = []

    def retarget(request):
        requests.append(request)
        return product

    method = SimpleNamespace(
        name="rl_tracking",
        retarget_managed=retarget,
        release_execution_result=lambda: released.append(True),
    )
    monkeypatch.setattr(task_module.RLTracking, "from_mapping", lambda options: method)

    def write_result(self, received, source, **kwargs):
        assert received is product
        assert source == reference_path
        if write_fails:
            raise RuntimeError("write failed")
        return tmp_path / "physics-output"

    monkeypatch.setattr(task_module.PhysicsRetargetArtifactWriter, "write", write_result)
    with initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base="1.3"):
        config = compose(
            config_name="base",
            overrides=[
                "+stage=rl_train",
                "stage/rl_train/simulator=mujoco",
                f"artifact_input.path={reference_path}",
                f"artifact.root={tmp_path / 'artifacts'}",
            ],
        )
    if write_fails:
        with pytest.raises(RuntimeError, match="write failed"):
            task_module.RlTrainCommand().run(config)
    else:
        result = task_module.RlTrainCommand().run(config)
        assert result.artifacts == (tmp_path / "physics-output",)
        assert result.metadata["simulator"] == "mujoco"
    assert released == [True]
    assert requests[0].backend_configuration == OmegaConf.to_container(
        config.rl_train.simulator, resolve=True
    )
    assert requests[0].prerequisite_validation_snapshot["method_owned"]["method"] == "rl_tracking"


def test_rl_scale_binding_requires_the_reference_robot() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base="1.3"):
        config = compose(config_name="base", overrides=[
            "+stage=rl_train", "robot=vw_free_sharpa_wave",
        ])
    asset = SimpleNamespace(components={}, configuration={})
    with pytest.raises(ValueError, match="input reference robot dual_crx5ia_v2_sharpa_wave"):
        task_module._bind_rl_normalization(config, asset, "dual_crx5ia_v2_sharpa_wave")
    with pytest.raises(ValueError, match="top-level robot"):
        task_module._bind_rl_normalization(
            OmegaConf.create({}), asset, "dual_crx5ia_v2_sharpa_wave"
        )
