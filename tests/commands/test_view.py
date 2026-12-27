"""The viewers of the stages, without a browser."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    load_human_demo_artifact,
)
from leanretarget.commands import create_command, view
from leanretarget.visualization import action
from leanretarget.visualization.demo import COLLISION, OBJECTS, SUPPORTS
from leanretarget.visualization.mjcf import geom_owners
from tests.artifacts.test_postprocessed_human_demo_artifact import (
    _canonical,
    _postprocessed,
    _source_fingerprint,
)

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "conf"


def _show(monkeypatch, name: str, path: Path, *overrides: str):
    shown = []
    monkeypatch.setattr(view, "play", lambda *received: shown.append(received))
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        config = compose(config_name="base", overrides=[
            f"+view={name}", f"artifact_input.path={path}", "visualization.port=9000", *overrides,
        ])
    create_command(f"view_{name}").run(config)
    ((scene, host, port),) = shown
    assert (host, port) == ("127.0.0.1", 9000)
    return scene


def test_demo_viewer_shows_an_imported_or_a_postprocessed_demo(tmp_path, monkeypatch) -> None:
    demo, assets = _canonical()
    imported = HumanDemoArtifactWriter(tmp_path).write(demo, assets)
    postprocessed = PostprocessedHumanDemoArtifactWriter(tmp_path).write(
        _postprocessed(load_human_demo_artifact(imported).demo, _source_fingerprint(imported)),
        imported,
    )
    for path, title in (
        (imported, "Human demonstration"), (postprocessed, "Postprocessed demonstration"),
    ):
        scene = _show(monkeypatch, "demo", path)
        assert scene.title == title
        assert OBJECTS in scene.layers


ACTION_SCENE = """<mujoco><worldbody>
  <geom type="plane" size="1 1 .1"/>
  <body name="table"><geom type="box" size=".5 .5 .1"/></body>
  <body name="right_wrist"><freejoint name="wrist"/><geom size=".1"/>
    <geom size=".1" group="3"/></body>
  <body name="object" mocap="true"><geom size=".1"/><geom size=".1" group="3"/></body>
</worldbody></mujoco>"""


def test_action_viewer_shows_the_saved_states_over_the_reference(tmp_path, monkeypatch) -> None:
    demo, _ = _canonical()
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene/action_scene.xml").write_text(ACTION_SCENE)
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (3, 1))

    def moved(x):
        return pose + np.eye(7)[0] * x

    arrays = {
        "state_timestamps": demo.timestamps, "qpos": moved(1), "nominal_qpos": moved(2),
        # The objects are saved at every physics step, twice as often.
        "object_timestamps": np.interp(np.arange(5) / 2, np.arange(3), demo.timestamps),
        "object_part_pose": np.stack([moved(i)[:1] for i in range(5)]),
        "reference_source_timestamps": demo.timestamps, "reference_robot_q": moved(3),
        "reference_robot_joint_names": np.array(["wrist"]),
        "reference_robot_joint_units": np.array(["pose_wxyz"]),
    }
    monkeypatch.setattr(
        "leanretarget.artifacts.action_retarget.load_action_retarget_artifact",
        lambda path: SimpleNamespace(
            path=path, product=SimpleNamespace(arrays=arrays), source=SimpleNamespace(
                reference=SimpleNamespace(robot_id="robot"),
                source=SimpleNamespace(postprocessed=SimpleNamespace(demo=demo)),
            ),
        ),
    )
    for trajectory, x in (("optimized", 1), ("nominal", 2)):
        scene = _show(monkeypatch, "action", tmp_path, f"visualization.trajectory={trajectory}")
        tracks = {track.layers[0]: track for track in scene.tracks if hasattr(track, "poses")}
        assert set(tracks) == {
            SUPPORTS, "Right robot hand", OBJECTS, COLLISION, action.REFERENCE,
        }
        np.testing.assert_allclose(tracks["Right robot hand"].poses[:, 0], x)
        np.testing.assert_allclose(tracks[action.REFERENCE].poses[:, 0], 3)
        np.testing.assert_allclose(tracks[OBJECTS].poses[:, 0], [0, 2, 4])
    with pytest.raises(ValueError, match="must be one of optimized, nominal"):
        action.load_scene(tmp_path, "other")


def test_robot_geoms_belong_to_the_component_that_moves_them() -> None:
    """A torso that carries both arms belongs to the component that stores its joint."""
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="base"><geom name="base" size=".1"/>
        <body name="torso"><joint name="torso"/><geom name="torso" size=".1"/>
          <body><joint name="right"/><geom name="right" size=".1"/></body>
          <body><joint name="left"/><geom name="left" size=".1"/>
            <geom name="hull" size=".1" group="3"/></body>
        </body></body>
    </worldbody></mujoco>""")

    def owners(shared, **options):
        robot = SimpleNamespace(
            components={
                "left": SimpleNamespace(joint_names=("left", "torso")),
                "right": SimpleNamespace(joint_names=("right",)),
            },
            resolve_representation=lambda name: SimpleNamespace(
                semantics={"shared_joint_groups": {"body": shared}}
            ),
        )
        return {model.geom(g).name: c for g, c in geom_owners(model, robot, **options).items()}

    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    with pytest.raises(ValueError, match="'base' must belong to exactly one component"):
        owners(["torso"])
    model.geom("base").group[:] = 4  # Not shown.
    assert owners(["torso"]) == {"torso": "left", "right": "right", "left": "left"}
    assert owners(["torso"], collision=True) == {"hull": "left"}
