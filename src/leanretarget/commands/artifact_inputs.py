"""Shared preflight and lineage materialization of the pipeline stages."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from leanretarget.artifacts.store import (
    find_artifact_store,
    materialize_artifact_lineage,
)

_POLICIES = frozenset({"copy", "error", "prompt"})


def prepare_artifact_inputs(
    artifact_root: Path,
    inputs: Mapping[str, Path | None],
    policy_value: object = "copy",
    *,
    interactive_terminal: Callable[[], bool] | None = None,
    allow_unmarked_manifest: bool = False,
) -> dict[str, Path | None]:
    """Ensure artifact inputs belong to the output store.

    Cross-store inputs are copied together with their complete declared
    lineage. The returned paths always point at the store used by the stage,
    including when the caller supplied a manifest file instead of its parent
    directory.
    """
    policy = _store_mismatch_policy(policy_value)
    output_store = artifact_root.expanduser().resolve()
    candidates: list[tuple[str, Path]] = []
    for label, value in inputs.items():
        if value is not None:
            candidates.append((label, Path(value).expanduser()))

    mismatches: list[tuple[str, Path, Path]] = []
    for label, candidate in candidates:
        resolved_candidate = candidate.resolve()
        try:
            input_store = find_artifact_store(candidate)
        except ValueError as error:
            # A run-local output store can start without its marker. An
            # external unmarked path has no trustworthy lineage to copy.
            if resolved_candidate.is_relative_to(output_store) or (
                allow_unmarked_manifest and _has_manifest(resolved_candidate)
            ):
                continue
            raise ValueError(
                f"{label} is outside a marked artifact store: {resolved_candidate}. "
                "Place the input in a marked store before running the command."
            ) from error
        if input_store != output_store:
            mismatches.append((label, input_store, resolved_candidate))

    if not mismatches:
        return {label: (None if value is None else value) for label, value in inputs.items()}

    mismatch_summary = "; ".join(
        f"{label} store={store}" for label, store, _ in mismatches
    )
    if policy == "error":
        raise ValueError(
            "artifact input/output stores differ ("
            f"{mismatch_summary}; output store={output_store}). "
            "Rerun with artifact_input.store_mismatch_policy=copy to stage the "
            "complete input lineage before running the command."
        )
    if policy == "prompt":
        can_prompt = _interactive_terminal if interactive_terminal is None else interactive_terminal
        if not can_prompt():
            raise ValueError(
                "artifact input/output stores differ and this execution cannot prompt "
                f"({mismatch_summary}; output store={output_store}). "
                "Rerun with artifact_input.store_mismatch_policy=copy to stage the "
                "complete input lineage before running the command."
            )
        try:
            answer = input(
                "Artifact input/output stores differ:\n"
                f"  {mismatch_summary}; output store={output_store}\n"
                "Copy the complete input lineage into the output store using ordinary "
                "copies and continue? [y/N] "
            )
        except EOFError as error:
            raise ValueError(
                "artifact lineage copy was not confirmed; nothing was started. "
                "Rerun with artifact_input.store_mismatch_policy=copy to stage it explicitly."
            ) from error
        if answer.strip().lower() not in {"y", "yes"}:
            raise ValueError(
                "artifact lineage copy declined; nothing was started. "
                "Rerun with artifact_input.store_mismatch_policy=copy or confirm with 'y'."
            )

    staged: dict[Path, Path] = {}
    for _label, _store, candidate in mismatches:
        staged_path = materialize_artifact_lineage(candidate, output_store)
        staged.setdefault(candidate, staged_path)
        if candidate.is_file():
            staged.setdefault(candidate.parent, staged_path)

    result: dict[str, Path | None] = {}
    for label, value in inputs.items():
        if value is None:
            result[label] = None
            continue
        resolved = Path(value).expanduser().resolve()
        result[label] = staged.get(resolved, resolved)
    return result


def _store_mismatch_policy(value: object) -> str:
    """Validate the explicit policy used for cross-store inputs."""
    policy = str(value or "copy").strip().lower()
    if policy not in _POLICIES:
        raise ValueError(
            "artifact_input.store_mismatch_policy must be one of: copy, error, prompt"
        )
    return policy


def _interactive_terminal() -> bool:
    """Return whether stdin/stdout can safely support a confirmation prompt."""
    stdin_isatty = getattr(sys.stdin, "isatty", None)
    stdout_isatty = getattr(sys.stdout, "isatty", None)
    return bool(
        callable(stdin_isatty)
        and callable(stdout_isatty)
        and stdin_isatty()
        and stdout_isatty()
    )


def _has_manifest(path: Path) -> bool:
    """Return whether a lightweight test double exposes an artifact manifest."""
    directory = path.parent if path.is_file() else path
    return any(
        (directory / name).is_file()
        for name in ("manifest.json", "asset.json", "resource.json")
    )
