"""Fixed object points and optional human-segment contact features."""

from leanretarget.postprocess_human_demo.processor import (
    FixedObjectPointProfile,
    HumanFeatureConfig,
    HumanFeaturePostprocessor,
    fixed_object_point_profile_fingerprint,
)

__all__ = [
    "HumanFeatureConfig",
    "HumanFeaturePostprocessor",
    "FixedObjectPointProfile",
    "fixed_object_point_profile_fingerprint",
]
