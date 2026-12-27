"""Tracking sensors and generalized state must describe the same physical instant."""

import numpy as np
import pytest
import torch

from leanretarget.physics_retarget.tracking.backend.state import TaskStateReader


def test_policy_tracking_matches_current_hinge_state(tmp_path):
    """The read plan publishes joint state and body poses of one physical instant."""
    pytest.importorskip("unilab")
    from unilab.base.backend_factory import create_backend
    from unilab.base.entity import EntityCfg, EntityScene
    from unilab.base.scene import SceneCfg

    scene = tmp_path / "hinge.xml"
    scene.write_text('''<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="unused"><geom type="sphere" size=".01"/></body>
      <body name="root"><geom type="sphere" size=".01" contype="0" conaffinity="0"/>
        <body name="top"><joint name="hinge" axis="0 0 1"/>
          <geom type="sphere" size=".02" pos=".2 0 0"/>
        </body>
      </body>
    </worldbody></mujoco>''')
    bodies = ("root", "top")
    cfg = SceneCfg(model_file=str(scene), entities={"robot": EntityCfg(
        root_body_name="root", joint_names=("hinge",), body_names=bodies,
    )})
    backend = create_backend(
        "mujoco", cfg, num_envs=1, sim_dt=0.01, body_state_required=True,
        base_name="root", tracked_body_names=bodies,
    )
    try:
        backend.materialize()
        scene = EntityScene.from_scene_cfg(cfg, backend, device="cpu")
        reader = TaskStateReader(backend, scene, scene["robot"], (), bodies, (), device="cpu")
        backend.set_state_tensor(torch.tensor([0]), torch.tensor([[.2]]), torch.tensor([[1.0]]))
        for _ in range(3):
            backend.step_tensor(torch.empty((1, 0)), nsteps=2)
            # Physics advanced: the task drops its last packet before reading again.
            reader.invalidate()
            values = reader.read()
            q = values["robot_q"][0, 0].item()
            assert q > .2
            _, quat = reader.body_pose(("top",))
            np.testing.assert_allclose(
                quat[0, 0], [np.cos(q / 2), 0, 0, np.sin(q / 2)], atol=1e-7,
            )
            torch.testing.assert_close(reader.generalized_state()["qpos"], values["robot_q"])
    finally:
        backend.cleanup_scene_assets()
