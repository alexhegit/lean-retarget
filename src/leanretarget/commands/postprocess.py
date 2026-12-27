"""Prepare an imported demonstration for the later stages."""

import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from leanretarget.artifacts import (
    PostprocessedHumanDemoArtifactWriter,
    load_human_demo_artifact,
)
from leanretarget.commands.artifact_inputs import prepare_artifact_inputs
from leanretarget.commands.base import CommandResult
from leanretarget.h2r.input import h2r_binding
from leanretarget.postprocess_human_demo import HumanFeaturePostprocessor


class PostprocessCommand:
    name = "postprocess"

    def run(self, config: DictConfig) -> CommandResult:
        artifact_root = Path(config.artifact.root).expanduser()
        paths = prepare_artifact_inputs(
            artifact_root,
            {"artifact_input.path": Path(config.artifact_input.path).expanduser()},
            config.artifact_input.get("store_mismatch_policy", "copy"),
            allow_unmarked_manifest=True,
        )
        loaded = load_human_demo_artifact(paths["artifact_input.path"])
        if set(loaded.collision_bindings) != set(loaded.demo.objects):
            raise ValueError(
                "the imported demonstration has no collision shapes; run leanretarget import again"
            )
        sides = h2r_binding(loaded.demo)["hand_sides"]
        options = OmegaConf.to_container(config.postprocess, resolve=True)
        # The task decides the participating hands; a method option may not change them.
        if options.get("hand_sides") is not None and set(options["hand_sides"]) != set(sides):
            raise ValueError("postprocessing hand_sides must match the h2r task hands")
        options["hand_sides"] = tuple(sides)
        method = HumanFeaturePostprocessor.from_options(options)
        manifest = json.loads((loaded.path / "manifest.json").read_text(encoding="utf-8"))
        result = method.postprocess(
            loaded.demo,
            loaded.object_assets,
            source_artifact_fingerprint=manifest["artifact_fingerprint"],
            collision_bindings=loaded.collision_bindings,
        )
        path = PostprocessedHumanDemoArtifactWriter(artifact_root).write(result, loaded.path)
        return CommandResult(
            self.name,
            artifacts=(path,),
            metadata={
                "postprocessed_demo_id": result.postprocessed_demo_id,
                "postprocessor": result.provenance.postprocessor,
                "source_artifact": str(loaded.path),
            },
        )
