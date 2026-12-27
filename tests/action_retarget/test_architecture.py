"""Layering of ``action_retarget``: static import boundaries and import-time hygiene.

AST checks keep the package's layer rules without an import-linter dependency.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src" / "leanretarget"
PACKAGE = SOURCE / "action_retarget"


def module_name(path: Path) -> str:
    parts = list(path.relative_to(SOURCE).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imports(path: Path) -> set[str]:
    """Absolute names imported at runtime, i.e. outside ``if TYPE_CHECKING`` blocks."""
    package = module_name(path).split(".")
    found = set()

    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and ast.unparse(child.test) == "TYPE_CHECKING":
                continue
            if isinstance(child, ast.Import):
                found.update(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = package[: len(package) - child.level] if child.level else []
                prefix = ".".join([*base, child.module] if child.module else base)
                found.update(
                    f"{prefix}.{alias.name}" if prefix else alias.name for alias in child.names
                )
            visit(child)

    visit(ast.parse(path.read_text()))
    return found


def leanretarget_imports(path: Path) -> set[str]:
    return {name for name in imports(path) if name.startswith("leanretarget")}


def test_command_only_reaches_the_facade():
    command = SOURCE / "commands" / "action.py"
    reached = {name for name in imports(command) if name.startswith("leanretarget.action_retarget")}
    assert reached == {"leanretarget.action_retarget"}


AR = "leanretarget.action_retarget."


@pytest.mark.parametrize(
    "relative, allowed",
    [
        (("scene",), {AR + "problem", AR + "scene", AR + "layout"}),
        (("world.py",), {AR + "layout", AR + "problem"}),
        (
            ("methods",),
            {
                AR + "layout",
                AR + "problem",
                AR + "objective",
                AR + "result",
                AR + "evaluate",
                AR + "world",
                AR + "methods.ilqr",
                AR + "scene.derive",
                AR + "scene.topology",
            },
        ),
        (
            ("evaluate.py",),
            {AR + "world", AR + "problem", AR + "result"},
        ),
    ],
)
def test_layers_only_import_downwards(relative, allowed):
    target = PACKAGE.joinpath(*relative)
    files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
    assert files
    for path in files:
        assert_all_allowed(path, allowed)


def assert_all_allowed(path: Path, allowed: set[str]):
    for name in leanretarget_imports(path):
        assert any(name == ok or name.startswith(ok + ".") for ok in allowed), (path, name)


def test_core_objects_do_not_know_worlds_or_methods():
    for name in ("result.py", "layout.py"):
        assert not leanretarget_imports(PACKAGE / name), name
    assert_all_allowed(PACKAGE / "problem.py", {AR + "layout.Layout"})
    assert_all_allowed(PACKAGE / "product.py", {"leanretarget.contracts.reference.joint_columns"})
    assert_all_allowed(PACKAGE / "objective.py", {AR + "problem"})


def test_methods_never_see_tasks_artifacts_or_hydra():
    forbidden = (
        "leanretarget.commands",
        "leanretarget.artifacts",
        "leanretarget.runtime",
        "hydra",
        "omegaconf",
    )
    for path in sorted((PACKAGE / "methods").rglob("*.py")):
        for name in imports(path):
            assert not name.startswith(forbidden), (path, name)


def test_native_kernels_only_use_the_ilqr_internal_protocol():
    # The kernels may read the problem, the tree topology and the world they step;
    # nothing above them.
    allowed = {
        AR + "layout",
        AR + "world",
        AR + "methods.ilqr.components",
        AR + "methods.ilqr.native",
        AR + "scene.derive",
        AR + "scene.topology",
        AR + "problem",
    }
    for path in sorted((PACKAGE / "methods" / "ilqr" / "native").rglob("*.py")):
        assert_all_allowed(path, allowed)


def test_hydra_stays_in_the_api_module():
    for path in PACKAGE.rglob("*.py"):
        if path.name != "api.py":
            assert not {"hydra", "omegaconf"} & imports(path), path


def test_facade_import_is_lightweight():
    code = (
        "import sys; import leanretarget.action_retarget; import torch; "
        "loaded = {m.split('.')[0] for m in sys.modules}; "
        "assert not {'unisim', 'warp', 'numba'} & loaded, loaded; "
        "assert not torch.cuda.is_initialized()"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
