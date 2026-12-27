"""Import the demonstration of an h2r task: hands, objects, table and collision shapes."""

from pathlib import Path

from omegaconf import DictConfig

from leanretarget.artifacts import HumanDemoArtifactWriter
from leanretarget.commands.base import CommandResult
from leanretarget.h2r.input import import_human_demo, import_object_resources, load_task


class ImportCommand:
    name = "import"

    def run(self, config: DictConfig) -> CommandResult:
        settings = config["import"]
        value = settings.task
        if not isinstance(value, str) or not value.strip():
            raise ValueError("import.task must name an h2r task directory")
        task = load_task(value)
        demo, assets = import_human_demo(
            task,
            fingertip_keypoints=settings.fingertip_keypoints,
            task_path=value,
        )
        path = HumanDemoArtifactWriter(Path(config.artifact.root)).write(
            demo, assets, import_object_resources(task.demo, assets)
        )
        return CommandResult(
            self.name,
            artifacts=(path,),
            metadata={
                "demo_id": demo.demo_id,
                "dataset_id": demo.dataset_id,
                "sequence_id": demo.source.sequence_id,
                "task_id": task.task_id,
                "h2r_demo_id": task.demo.demo_id,
                "robot_id": task.robot.robot_id,
            },
        )
