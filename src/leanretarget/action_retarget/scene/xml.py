"""XML surgery shared by the action scene and its dynamics-only derivatives."""

import xml.etree.ElementTree as ET

import mujoco


def parent_map(root):
    return {child: parent for parent in root.iter() for child in parent}


def freeze_inertias(world, model):
    """Replace authored inertials with compiled ones before geometry is removed."""
    for element in world.iter("body"):
        body = model.body(element.get("name"))
        inertial = element.find("inertial")
        if inertial is not None:
            element.remove(inertial)
        if body.mass[0] > 0:
            ET.SubElement(
                element,
                "inertial",
                mass=str(body.mass[0]),
                pos=" ".join(map(str, body.ipos)),
                quat=" ".join(map(str, body.iquat)),
                diaginertia=" ".join(map(str, body.inertia)),
            )


def remove_visuals(world):
    parents = parent_map(world)
    for element in list(world.iter()):
        if element.tag in {"geom", "site", "camera", "light"}:
            parents[element].remove(element)


def strip_assets(root):
    """Drop asset declarations and references once no geometry needs them."""
    asset = root.find("asset")
    if asset is not None:
        root.remove(asset)
    for element in root.iter():
        for name in ("mesh", "material", "texture", "hfield"):
            element.attrib.pop(name, None)


def resolve_files(root, base):
    """Make remaining ``file`` references absolute so string compilation finds them."""
    for element in root.iter():
        file = element.get("file")
        if file is not None:
            element.set("file", str((base / file).resolve()))


def compile_model(root) -> mujoco.MjModel:
    """Compile a derived scene in memory; no assets remain to locate on disk."""
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
