"""Commands that play the result of a stage in the browser."""

from pathlib import Path

from omegaconf import DictConfig

from leanretarget.commands.base import CommandResult
from leanretarget.visualization import action, demo, reference
from leanretarget.visualization.player import play
from leanretarget.visualization.scene import Scene


class _ViewCommand:
    """Load a scene and serve it until the user stops the viewer."""

    name: str

    def run(self, config: DictConfig) -> CommandResult:
        settings = config.visualization
        scene = self.load(Path(config.artifact_input.path).expanduser(), settings)
        play(scene, settings.host, settings.port)
        return CommandResult(self.name, metadata={"frame_count": len(scene.timestamps)})

    def load(self, path: Path, settings: DictConfig) -> Scene:
        raise NotImplementedError


class ViewDemoCommand(_ViewCommand):
    """Show the result of ``leanretarget import`` or ``leanretarget postprocess``."""

    name = "view_demo"

    def load(self, path, settings):
        return demo.load_scene(path)


class ViewReferenceCommand(_ViewCommand):
    name = "view_reference"

    def load(self, path, settings):
        return reference.load_scene(path)


class ViewActionCommand(_ViewCommand):
    name = "view_action"

    def load(self, path, settings):
        return action.load_scene(path, settings.trajectory)
