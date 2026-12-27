"""Contact payloads using the existing artifact field and array names."""

from typing import Mapping

import numpy as np

from leanretarget.contracts.contact_reference import (
    ContactReference,
    ObjectContacts,
    SurfacePartition,
)


def contact_payload(contacts: ContactReference | None) -> tuple[dict, dict]:
    """Return manifest metadata and numeric arrays for the existing artifact writer."""
    if contacts is None:
        return {}, {}
    arrays = {
        "contact_timestamps": contacts.timestamps,
        "contact_source_frame_indices": contacts.source_frame_indices,
    }
    record = {
        "version": 2,
        "kind": contacts.kind,
        "frame": "object_part_local",
        "unit": "m",
        "timestamps": "contact_timestamps",
        "source_frame_indices": "contact_source_frame_indices",
        "hand_sides": list(contacts.hand_sides),
        "names": list(contacts.names),
        "parameters": dict(contacts.parameters),
        "partitions": {},
        "objects": {},
        "mapping_snapshot": dict(contacts.mapping_snapshot),
        "robot_id": contacts.robot_id,
        "robot_asset_fingerprint": contacts.robot_asset_fingerprint,
    }
    for side, partition in sorted(contacts.partitions.items()):
        item = {
            "topology_fingerprint": partition.topology_fingerprint,
            "model_fingerprint": partition.model_fingerprint,
        }
        for name in ("vertex_segment_ids", "face_indices", "barycentric", "sample_segment_ids"):
            key = f"contact_{side}_{name}"
            arrays[key] = getattr(partition, name)
            item[name] = key
        record["partitions"][side] = item
    for index, (name, contact) in enumerate(sorted(contacts.objects.items())):
        item = {
            "asset_fingerprint": contact.asset_fingerprint,
            "part_names": list(contact.part_names),
        }
        for field_name in ("is_contact", "point_local", "valid"):
            key = f"contact_object_{index}_{field_name}"
            arrays[key] = getattr(contact, field_name)
            item[field_name] = key
        record["objects"][name] = item
    return record, arrays


def load_contacts(
    record: Mapping | None, arrays: Mapping[str, np.ndarray]
) -> ContactReference | None:
    """Restore the contact reference payload; absence stays absent."""
    if not record:
        return None
    if record["version"] != 2 or record["frame"] != "object_part_local" or record["unit"] != "m":
        raise ValueError("unsupported contact representation")
    partitions = {
        side: SurfacePartition(
            topology_fingerprint=item["topology_fingerprint"],
            model_fingerprint=item["model_fingerprint"],
            **{
                name: arrays[item[name]]
                for name in (
                    "vertex_segment_ids",
                    "face_indices",
                    "barycentric",
                    "sample_segment_ids",
                )
            },
        )
        for side, item in record["partitions"].items()
    }
    objects = {
        name: ObjectContacts(
            asset_fingerprint=item["asset_fingerprint"],
            part_names=tuple(item["part_names"]),
            **{key: arrays[item[key]] for key in ("is_contact", "point_local", "valid")},
        )
        for name, item in record["objects"].items()
    }
    return ContactReference(
        kind=record["kind"],
        timestamps=arrays[record["timestamps"]],
        source_frame_indices=arrays[record["source_frame_indices"]],
        hand_sides=tuple(record["hand_sides"]),
        names=tuple(record["names"]),
        objects=objects,
        parameters=record["parameters"],
        partitions=partitions,
        mapping_snapshot=record["mapping_snapshot"],
        robot_id=record["robot_id"],
        robot_asset_fingerprint=record["robot_asset_fingerprint"],
    )
