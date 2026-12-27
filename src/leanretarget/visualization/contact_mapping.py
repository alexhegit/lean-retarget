"""Contact-mapping drafts and targeted writes to the selected robot YAML."""

from __future__ import annotations

import difflib
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from leanretarget.contracts.contact_reference import CONTACT_LINK_NAMES
from leanretarget.scene.contacts.reference import validate_mapping
from leanretarget.scene.contacts.robot_geometry import collision_link_names


class ContactMappingDraft:
    """Independent robot-link sets for each human link, with undo and YAML persistence."""

    def __init__(self, robot, path: Path | None = None):
        self.robot = robot
        self.collision_links = collision_link_names(robot)
        self.links = {
            name: {
                link for link in self.collision_links if link.startswith(f"{component.hand_side}_")
            }
            for name, component in robot.components.items()
        }
        mapping = robot.configuration.get("contact_mapping")
        components = {}
        for name, component in robot.components.items():
            previous = mapping["components"][name]["groups"] if mapping else {}
            groups = {}
            for segment in CONTACT_LINK_NAMES:
                links = [
                    link
                    for group in previous.values()
                    if segment in group["human_segments"]
                    for link in group["robot_links"]
                ]
                groups[segment] = {
                    "human_segments": [segment],
                    "robot_links": list(dict.fromkeys(links)),
                }
            components[name] = {"hand_side": component.hand_side, "groups": groups}
        self.mapping = {"robot": robot.robot_id, "components": components}
        self.saved = deepcopy(self.mapping)
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.file = MappingFile(path) if path is not None else None

    @property
    def dirty(self) -> bool:
        return self.mapping != self.saved

    def groups(self, component: str) -> dict:
        return self.mapping["components"][component]["groups"]

    def owners(self, component: str, link: str) -> list[str]:
        return [
            name for name, group in self.groups(component).items() if link in group["robot_links"]
        ]

    def group_for_segment(self, component: str, segment: str) -> str | None:
        return next(
            (
                name
                for name, group in self.groups(component).items()
                if segment in group["human_segments"]
            ),
            None,
        )

    def set_link(self, component: str, segment: str, link: str, *, assigned: bool):
        """Add or remove from this human link only; other assignments are untouched."""
        if link not in self.collision_links:
            raise ValueError(f"Unknown robot collision link: {link}")
        if segment not in self.groups(component):
            raise ValueError("Select a human link before editing its robot links.")
        links = self.groups(component)[segment]["robot_links"]
        if (link in links) == assigned:
            return
        self.undo_stack.append(deepcopy(self.mapping))
        self.redo_stack.clear()
        if assigned:
            links.append(link)
        else:
            links.remove(link)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(deepcopy(self.mapping))
            self.mapping = self.undo_stack.pop()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(deepcopy(self.mapping))
            self.mapping = self.redo_stack.pop()

    def restore(self):
        if self.dirty:
            self.undo_stack.append(deepcopy(self.mapping))
            self.mapping = deepcopy(self.saved)
            self.redo_stack.clear()

    def errors(self) -> list[str]:
        """Check identities and link names; empty or shared link sets are valid."""
        errors = []
        try:
            validate_mapping(self.mapping, self.robot, self.collision_links)
        except (ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
        return errors

    def diff(self) -> str:
        if self.file is None:
            return "No writable robot config selected."
        return "".join(
            difflib.unified_diff(
                self.file.original.splitlines(keepends=True),
                self.file.render(self.mapping).splitlines(keepends=True),
                fromfile=str(self.file.path),
                tofile="mapping draft",
            )
        )

    def save(self):
        errors = self.errors()
        if errors:
            raise ValueError("\n".join(errors))
        if self.file is None:
            raise ValueError("No writable robot config selected.")
        self.file.save(self.mapping)
        self.saved = deepcopy(self.mapping)


class _MappingDumper(yaml.SafeDumper):
    """Keep the short segment/link lists readable in robot configs."""


_MappingDumper.add_representer(
    list,
    lambda dumper, value: dumper.represent_sequence(
        "tag:yaml.org,2002:seq", value, flow_style=True
    ),
)


class MappingFile:
    """Replace only contact_mapping; retain neighboring YAML and detect external edits."""

    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        self.original = self.path.read_text()

    def render(self, mapping: dict) -> str:
        document = yaml.compose(self.original)
        if not isinstance(document, yaml.MappingNode):
            raise ValueError("Robot config must be a YAML mapping.")
        value = deepcopy(mapping)
        raw = yaml.safe_load(self.original)
        if raw.get("name") != mapping["robot"]:
            raise ValueError("Save target has a different robot.name.")
        previous = raw.get("contact_mapping") or {}
        value["robot"] = previous.get("robot", "${..name}")
        # A single-hand task edits only its own component in the shared robot YAML.
        value["components"] = {**previous.get("components", {}), **value["components"]}
        block = yaml.dump(
            {"contact_mapping": value},
            Dumper=_MappingDumper,
            allow_unicode=True,
            sort_keys=False,
            width=100,
        )
        for key, node in document.value:
            if key.value == "contact_mapping":
                start, end = key.start_mark.index, node.end_mark.index
                # Collection end marks can include comments preceding the next root key.
                suffix = self.original[start:end].splitlines(keepends=True)
                while suffix and (not suffix[-1].strip() or suffix[-1].lstrip().startswith("#")):
                    end -= len(suffix.pop())
                if node.end_mark.column:
                    # Inline null/{} values end before their newline and optional comment.
                    line_end = self.original.find("\n", end)
                    if line_end < 0:
                        line_end = len(self.original)
                    comment = self.original[end:line_end].strip()
                    if comment:
                        block += comment + "\n"
                    end = min(line_end + 1, len(self.original))
                return self.original[:start] + block + self.original[end:]
        return self.original.rstrip("\n") + "\n" + block

    def save(self, mapping: dict):
        contents = self.render(mapping)
        reread = OmegaConf.to_container(OmegaConf.create(contents).contact_mapping, resolve=True)
        edited = {name: reread["components"][name] for name in mapping["components"]}
        if {**reread, "components": edited} != mapping:
            raise ValueError(
                "Saved YAML would resolve to a different mapping; no file was written."
            )
        if self.path.read_text() != self.original:
            raise ValueError(
                "Robot YAML changed on disk. Restart the viewer to reload before saving."
            )
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(contents)
                stream.flush()
                os.fchmod(stream.fileno(), self.path.stat().st_mode)
                if self.path.read_text() != self.original:
                    raise ValueError("Robot YAML changed on disk; draft was not saved.")
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)
        self.original = contents
