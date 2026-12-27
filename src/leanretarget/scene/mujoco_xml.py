"""Preserve mesh hull limits across MuJoCo 3.11 XML serialization."""

import xml.etree.ElementTree as ET
from functools import cache, wraps


def restore_mesh_hull_limits(root, spec):
    """Restore resolved mesh limits omitted by MjSpec.to_xml(), including defaults."""
    limits = {mesh.name: mesh.maxhullvert for mesh in spec.meshes if mesh.maxhullvert >= 4}
    for mesh in root.findall("asset/mesh"):
        if mesh.get("name") in limits:
            mesh.set("maxhullvert", str(limits[mesh.get("name")]))


@cache
def preserve_unisim_mesh_hull_limits():
    """Keep authored limits when UniSim binds tracking sensors.

    The pinned UniSim (see pyproject.toml) still exports ``spec.to_xml()``,
    which drops ``maxhullvert``.

    Patch only its in-process XML exporter; installed files and sensor injection
    stay unchanged. Remove this adapter when the pinned upstream preserves limits.
    """
    from unisim.backend.mujoco import xml

    original = xml._materialize_spec_xml

    @wraps(original)
    def materialize(spec, model_file):
        path = original(spec, model_file)
        if any(mesh.maxhullvert >= 4 for mesh in spec.meshes):
            tree = ET.parse(path)
            restore_mesh_hull_limits(tree.getroot(), spec)
            tree.write(path, encoding="utf-8", xml_declaration=True)
        return path

    xml._materialize_spec_xml = materialize
