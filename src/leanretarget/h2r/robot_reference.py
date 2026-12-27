"""Export a robot-kinematic reference as h2r-bench's neutral `h2r-robot-reference-v2`.

h2r-bench reads this file for the robot IK overlay in evaluation videos, without importing
LeanRetarget or reading its artifact store. The source artifact is verified by the normal loader.

    uv run python -m leanretarget.h2r.robot_reference REFERENCE_DIR OUTPUT_DIR
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from leanretarget.artifacts import load_robot_kinematic_reference_artifact
from leanretarget.h2r import METHOD
from leanretarget.h2r.input import h2r_binding

FORMAT = "h2r-robot-reference-v2"


def export(reference_path: Path, output: Path) -> Path:
    """Write `manifest.json` and `trajectory.npz` into a new output directory.

    Args:
        reference_path: Robot-kinematic reference artifact directory or manifest.
        output: New directory for the neutral reference.

    Returns:
        Path of the written manifest.
    """
    loaded = load_robot_kinematic_reference_artifact(reference_path)
    reference = loaded.reference
    binding = h2r_binding(loaded.source.postprocessed.demo)
    robot = reference.provenance.configuration["robot_asset_source"]
    arrays = {"timestamps": np.asarray(reference.timestamps, dtype=np.float64)}
    components = {}
    for name, component in reference.components.items():
        side = name.removesuffix("_hand")
        arrays[f"{side}_q"] = np.asarray(component.q, dtype=np.float64)
        validity = None
        if component.validity is not None:
            validity = f"{side}_validity"
            arrays[validity] = np.asarray(component.validity, dtype=bool)
        components[name] = {
            "q": f"{side}_q",
            "joint_names": list(component.joint_names),
            "joint_units": list(component.joint_units),
            "validity": validity,
        }
    output.mkdir(parents=True, exist_ok=False)
    trajectory = output / "trajectory.npz"
    np.savez(trajectory, **arrays)
    manifest = {
        "format": FORMAT,
        "task": {"demo_id": binding["demo_id"], "robot_id": robot["robot_id"]},
        "frame": reference.frame,
        "trajectory": {
            "path": trajectory.name,
            "sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        },
        "timestamps": "timestamps",
        "components": components,
        "provenance": {
            "method": METHOD,
            "task_id": binding["task_id"],
            "reference_id": reference.reference_id,
            "retargeter": reference.provenance.retargeter,
            "source_artifact": str(loaded.path),
        },
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="Robot-kinematic reference artifact")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    print(export(args.reference, args.output))


if __name__ == "__main__":
    main()
