"""Simulator parameters used by the native scene recipe."""

import hashlib
import json

TRACKING_PHYSICAL_PROFILE = "tracking_nominal_object_physics_v1"


def tracking_physical_profile_fingerprint(parameters) -> str:
    """Fingerprint the native scene's physical parameter mapping."""
    payload = json.dumps(
        {"profile_id": TRACKING_PHYSICAL_PROFILE, **parameters},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
