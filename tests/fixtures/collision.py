"""Explicit collision fixtures; tests do not run dataset mesh decomposition."""

import hashlib
import json

from leanretarget.contracts import object_asset_fingerprint
from leanretarget.contracts.object_collision import (
    ConvexCollisionPiece,
    ObjectCollisionResourceBinding,
    ObjectConvexDecomposition,
    collision_piece_sort_key,
    mesh_fingerprint,
)


def collision_resource(asset):
    pieces = tuple(
        sorted(
            (
                ConvexCollisionPiece(name=f"fixture_{name}", object_part=name, mesh=mesh)
                for name, mesh in asset.parts.items()
            ),
            key=collision_piece_sort_key,
        )
    )
    provenance = dict(
        object_asset_id=asset.asset_id,
        object_asset_fingerprint=object_asset_fingerprint(asset),
        recipe_id="fixture",
        source_mesh_variant="canonical",
        generator="fixture",
        generator_version="1",
        configuration={},
        frame="object_part_local",
        unit="m",
    )

    def digest(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()

    derivation = digest(provenance)
    resource_hash = digest(
        {
            "derivation_fingerprint": derivation,
            "pieces": [
                {"name": p.name, "object_part": p.object_part, **mesh_fingerprint(p.mesh)}
                for p in pieces
            ],
        }
    )
    return ObjectConvexDecomposition(
        **provenance,
        pieces=pieces,
        derivation_fingerprint=derivation,
        resource_fingerprint=resource_hash,
    )


def imported(demo, assets, fingerprint="b" * 64):
    """What an import passes on beside the demonstration and its meshes."""
    bindings = {}
    for name, track in demo.objects.items():
        resource = collision_resource(assets[track.asset_id])
        bindings[name] = ObjectCollisionResourceBinding(
            object_instance_id=name,
            object_asset_fingerprint=resource.object_asset_fingerprint,
            resource_fingerprint=resource.resource_fingerprint,
            resource=resource,
        )
    return {"source_artifact_fingerprint": fingerprint, "collision_bindings": bindings}
