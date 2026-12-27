"""Contact sensors of the fingertips and of the objects with the table and other supports."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from leanretarget.physics_retarget.tracking.scene import (
    TableSceneOptions,
    _add_fingertip_table_sensors,
)
from leanretarget.physics_retarget.tracking.terms.contacts import append_object_support_sensors

OBJECT_SCENE = """
<mujoco>
  <worldbody>
    <body name="table"><geom type="box" size="1 1 0.1"/></body>
    <body name="environment_shelf" pos="0.5 0 0.15"><geom type="box" size="0.05 0.05 0.05"/></body>
    <body name="hand" pos="0 0 0.6"><geom type="sphere" size="0.02"/></body>
    <body name="object_base" pos="0 0 0.16">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="object_lid" pos="0 0 0.06">
        <joint type="hinge" axis="1 0 0"/>
        <geom type="box" size="0.05 0.05 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("heights,contacts", [
    ((.09, .2), 1), ((.2, .09), 1), ((.09, .09), 2), ((.2, .2), 0),
])
def test_distal_sensor_sums_mesh_and_pad_world_normal_force(heights, contacts):
    root = ET.fromstring(f'''<mujoco><worldbody>
      <geom name="table_surface" type="plane" size="1 1 .1"/>
      <body name="distal"><freejoint/>
        <geom name="mesh" type="sphere" size=".1" pos="-.15 0 {heights[0]}" contype="1"/>
        <geom name="pad" type="sphere" size=".1" pos=".15 0 {heights[1]}" contype="1"/>
        <body name="tip" pos=".1 .2 .3"/>
      </body></worldbody></mujoco>''')
    _add_fingertip_table_sensors(
        root, ("right",), [{"hand_side": "right", "fingertip_bodies": ["tip"]}],
        TableSceneOptions(), contact_bodies={"tip": "distal"},
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == contacts
    force = np.zeros(6)
    total_normal = 0.0
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, force)
        total_normal += force[0]
    np.testing.assert_allclose(abs(data.sensor("fingertip_right_1_table").data[2]), total_normal)
    np.testing.assert_allclose(data.xpos[model.body("tip").id], [.1, .2, .3])


def test_multi_geom_table_sums_per_geom_netforce_sensors():
    root = ET.fromstring('''<mujoco><worldbody>
      <body name="table" pos="0 0 -.05">
        <geom name="table_surface" type="box" size=".3 .5 .05" pos="-.3 0 0"/>
        <geom name="extension" type="box" size=".3 .5 .05" pos=".3 0 0"/>
      </body>
      <body name="distal"><freejoint/>
        <geom name="mesh" type="sphere" size=".1" pos="-.15 0 .09" contype="1"/>
        <geom name="pad" type="sphere" size=".1" pos=".15 0 .09" contype="1"/>
        <body name="tip"/>
      </body></worldbody></mujoco>''')
    groups = _add_fingertip_table_sensors(
        root, ("right",), [{"hand_side": "right", "fingertip_bodies": ["tip"]}],
        TableSceneOptions(), contact_bodies={"tip": "distal"},
    )
    assert groups == [["fingertip_right_1_table", "fingertip_right_1_table_extension"]]
    assert all(not s.get("body2") for s in root.findall("sensor/contact"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 2
    force = np.zeros(6)
    total_normal = 0.0
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, force)
        total_normal += force[0]
    readings = [abs(data.sensor(name).data[2]) for name in groups[0]]
    assert min(readings) > 0
    np.testing.assert_allclose(sum(readings), total_normal)


@pytest.mark.parametrize("height,expected", [(0.15, True), (0.4, False)])
def test_object_subtree_contacts_with_static_supports(height, expected):
    root = ET.fromstring(OBJECT_SCENE)
    names = append_object_support_sensors(root, ["object_base"])
    assert names == [["object_0_support_table", "object_0_support_environment_shelf"]]
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    data.qpos[2] = height
    mujoco.mj_forward(model, data)
    found = [bool(data.sensor(name).data[0] > 0) for name in names[0]]
    assert found == [expected, False]
