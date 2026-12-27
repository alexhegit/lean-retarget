"""Retain GJK's separating direction when an unchanged cutoff rejects a pair."""

import ast
import hashlib
import importlib.util
import sys

from .precision_source import GJK_SOURCE, generated_source_dir


class RetainCutoffDirection(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        if node.name != "gjk":
            return node

        class InsertDirection(ast.NodeTransformer):
            def visit_Assign(self, statement):
                if (
                    len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Attribute)
                    and isinstance(statement.targets[0].value, ast.Name)
                    and statement.targets[0].value.id == "result"
                    and statement.targets[0].attr == "dist"
                    and isinstance(statement.value, ast.Name)
                    and statement.value.id == "FLOAT_MAX"
                ):
                    return [statement, *ast.parse("result.x1=x_k\nresult.x2=wp.vec3(0.0)").body]
                return statement

        return InsertDirection().visit(node)


def load_cutoff_module():
    source = GJK_SOURCE.read_text()
    tree = RetainCutoffDirection().visit(ast.parse(source))
    # Keep the original struct identities so the unchanged EPA kernel can consume
    # a GJK result from this local specialization.
    shared = ("Geom", "GJKResult")
    tree.body = [
        n for n in tree.body if not (isinstance(n, ast.ClassDef) and n.name in shared)
    ]
    package = __name__.rpartition(".")[0]
    tree.body.insert(
        0, ast.parse(f"from {package}.mjwarp_gjk import {', '.join(shared)}").body[0]
    )
    ast.fix_missing_locations(tree)
    generated = (
        source[: source.index("import math")]
        + "# GJK cutoff x1-x2 retains a direction, not a witness pair.\n"
        + ast.unparse(tree)
        + "\n"
    )
    digest = hashlib.sha256(generated.encode()).hexdigest()[:16]
    name = f"leanretarget_lean_ik_cutoff_{digest}"
    if name in sys.modules:
        return sys.modules[name]
    path = generated_source_dir() / f"{name}.py"
    if not path.exists():
        path.write_text(generated)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
