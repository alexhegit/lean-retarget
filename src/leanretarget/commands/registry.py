"""The commands that run from a Hydra configuration, by name."""

from __future__ import annotations

from importlib import import_module

from leanretarget.commands.base import Command

# (module under leanretarget.commands, class). A module is imported when its command is created,
# so one stage does not load the dependencies of the others. The configuration of the stages
# is in ``conf/stage/``, that of the viewers in ``conf/view/``.
COMMANDS = {
    "import": ("import_h2r", "ImportCommand"),
    "postprocess": ("postprocess", "PostprocessCommand"),
    "kinematic": ("kinematic", "KinematicCommand"),
    "action": ("action", "ActionCommand"),
    "rl_train": ("rl_train", "RlTrainCommand"),
    "view_demo": ("view", "ViewDemoCommand"),
    "view_reference": ("view", "ViewReferenceCommand"),
    "view_action": ("view", "ViewActionCommand"),
    "view_policy": ("view_policy", "ViewPolicyCommand"),
    "view_robot": ("view_robot", "ViewRobotCommand"),
}


def selection(name: str) -> str:
    """The Hydra override that selects the configuration of a command."""
    view = name.removeprefix("view_")
    return f"+stage={name}" if view == name else f"+view={view}"


def create_command(name: str) -> Command:
    """Import and construct one command."""
    try:
        module, class_name = COMMANDS[name]
    except KeyError as error:
        raise ValueError(f"unknown command {name!r}; available: {', '.join(COMMANDS)}") from error
    return getattr(import_module(f"leanretarget.commands.{module}"), class_name)()
