"""Focused tests for bench-native checkpoint playback."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from leanretarget.physics_retarget.tracking.training.playback import (
    CheckpointPlayOptions,
    record_policy_video,
    reference_qpos,
)


def test_checkpoint_play_options_round_trip() -> None:
    options = CheckpointPlayOptions(
        steps=90, num_envs=2, video_path="runs/play.mp4", observation_noise=True,
        video=False, viser=True, viser_port=9001,
    )
    assert CheckpointPlayOptions.from_mapping(options.to_mapping()) == options


def test_reference_qpos_writes_robot_and_free_object_reference(tmp_path) -> None:
    """Reference frames go into their qpos addresses; the last frame holds at the end."""
    mujoco = pytest.importorskip("mujoco")
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><worldbody>'
        '<body name="wrist"><freejoint name="wrist_joint"/><geom size="0.01"/>'
        '<body name="finger"><joint name="finger_joint"/><geom size="0.01"/></body></body>'
        '<body name="object"><freejoint name="object_root"/><geom size="0.02"/></body>'
        '</worldbody></mujoco>'
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    frames = 2
    robot_q = np.zeros((frames, 8))
    robot_q[:, 3] = 1.0
    robot_q[:, 0] = [0.1, 0.2]
    robot_q[:, 7] = [0.3, 0.4]
    object_pose = np.tile([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], (frames, 1))
    object_pose[:, 1] = [0.5, 0.6]
    program = SimpleNamespace(
        scene_xml=scene, frame_count=frames, robot_joint_names=("wrist_joint", "finger_joint"),
        robot_q=robot_q, object_joint_names=(), object_q=np.zeros((frames, 0)),
        object_roots=(("object", "object", "object_root"),), object_root_pose=object_pose,
    )

    result = reference_qpos(program, np.zeros((3, model.nq)))

    np.testing.assert_allclose(result[:, 0], [0.1, 0.2, 0.2])
    np.testing.assert_allclose(result[:, 7], [0.3, 0.4, 0.4])
    np.testing.assert_allclose(result[:, 9], [0.5, 0.6, 0.6])
    np.testing.assert_allclose(result[:, 11], 1.0)


@pytest.mark.parametrize("action_reference, steps, expected, overlay", [
    (False, None, 8, False), (True, None, 7, False), (False, 3, 3, False), (False, None, 8, True),
])
def test_policy_video_resolves_reference_length_and_preserves_explicit_steps(
    monkeypatch, tmp_path, action_reference, steps, expected, overlay
):
    """Reach the final reference target using either playback path, or honor an override."""
    from leanretarget.physics_retarget.tracking.training.reference_video import (
        ReferenceOverlayOptions,
    )

    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    calls = []
    environment = SimpleNamespace(
        _program=SimpleNamespace(
            frame_count=8, has_action_reference=action_reference, max_episode_steps=1000
        ),
        _validation_reference_start=5,
        _video_capture=None,
    )

    def reset():
        assert environment._validation_reference_start == 0
        return 0, {}

    def step(action):
        calls.append(action)
        return action + 1, 0, False, {}

    def render(*, output_video, **kwargs):
        output_video.touch()
        return output_video

    def run_playback(*, initialize, step, num_steps, output_video, **kwargs):
        observation = initialize()
        for _ in range(num_steps):
            observation = step(observation)
        return render(output_video=output_video)

    environment.run_playback = run_playback
    if overlay:
        monkeypatch.setitem(
            sys.modules,
            "leanretarget.physics_retarget.tracking.training.reference_video",
            SimpleNamespace(
                ReferenceVideo=lambda *_: SimpleNamespace(
                    capture=object(),
                    annotate=object(),
                    session=SimpleNamespace(render_snapshots=render),
                )
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "leanretarget.physics_retarget.tracking.training.reference_render",
            SimpleNamespace(reference_mesh_rendering=nullcontext),
        )
    actual_steps = record_policy_video(
        environment=environment,
        wrapped=SimpleNamespace(device="cpu", reset=reset, step=step),
        policy=lambda observation: observation,
        steps=steps,
        video_path=tmp_path / "video.mp4",
        torch_module=SimpleNamespace(inference_mode=nullcontext),
        reference_overlay=ReferenceOverlayOptions(mode="robot_object") if overlay else None,
    )
    assert actual_steps == len(calls) == expected
    assert environment._validation_reference_start == 5
    assert environment._video_capture is None
