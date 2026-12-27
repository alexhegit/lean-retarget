"""Build a method-local FP64 specialization of the vendored MJWarp convex solver.

The generated module lives in a per-user temporary directory and keeps the
upstream license. Changes are scalar precision and EPA stopping tolerance.
"""

import ast
import hashlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

GJK_SOURCE = Path(__file__).with_name("mjwarp_gjk.py")
POLYTOPE_FLOOR = None


def generated_source_dir():
    """Keep generated modules per user so shared machines do not collide in /tmp."""
    path = Path(tempfile.gettempdir()) / f"leanretarget-{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def configure_polytope_floor(value):
    """Select a numerical squared-distance floor before compiling FP64 kernels."""
    global POLYTOPE_FLOOR
    # A long-lived worker may solve several requests using the same kernels.
    if POLYTOPE_FLOOR is not None and value == POLYTOPE_FLOOR:
        return
    if f"{__package__}.precision" in sys.modules:
        raise RuntimeError("Configure the polytope floor before importing FP64 geometry")
    if not 0.0 < value <= 1e-17:
        raise ValueError("The optional FP64 polytope floor must tighten all three original floors")
    POLYTOPE_FLOOR = value


class DoublePrecision(ast.NodeTransformer):
    def __init__(self, polytope_floor=None):
        self.in_function = False
        self.function = None
        self.polytope_floor = polytope_floor

    def visit_FunctionDef(self, node):
        previous = self.in_function
        previous_name = self.function
        self.in_function = True
        self.function = node.name
        node = self.generic_visit(node)
        self.in_function = previous
        self.function = previous_name
        return node

    def visit_Name(self, node):
        if node.id == "float":
            return ast.copy_location(
                ast.Attribute(ast.Name("wp", ast.Load()), "float64", ast.Load()), node
            )
        if self.in_function and node.id in {
            "FLOAT_MIN",
            "FLOAT_MAX",
            "MINVAL",
            "MINVAL2",
            "MAXVAL",
            "MAXVAL2",
            "MIN_DIST2",
            "MIN_DIST3",
            "MIN_DIST4",
            "MIN_EPATOL",
            "FACE_TOL",
            "EDGE_TOL",
            "INTERSECT_TOL",
        }:
            # Warp 1.16 emits an uninitialized local for a bare assignment from
            # a module-level typed scalar. An explicit constructor emits the
            # intended constant (also used by upstream's lower2 initialization).
            return ast.copy_location(
                ast.Call(
                    ast.Attribute(ast.Name("wp", ast.Load()), "float64", ast.Load()), [node], []
                ),
                node,
            )
        return node

    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        replacements = {
            "float32": "float64",
            "vec2": "vec2d",
            "vec3": "vec3d",
            "vec4": "vec4d",
            "mat33": "mat33d",
        }
        if isinstance(node.value, ast.Name) and node.value.id == "wp" and node.attr in replacements:
            node.attr = replacements[node.attr]
        return node

    def visit_Constant(self, node):
        if self.in_function and isinstance(node.value, float):
            # EPA visibility is a squared-distance test. Its FP32-era 1e-10
            # floor must shrink along with the tighter distance stopping test.
            if self.function == "_epa" and node.value == 1e-10:
                node.value = 1e-16
            return ast.copy_location(
                ast.Call(
                    ast.Attribute(ast.Name("wp", ast.Load()), "float64", ast.Load()), [node], []
                ),
                node,
            )
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if self.function == "_epa" and isinstance(node.left, ast.Name) and len(node.ops) == 1:
            right = node.comparators[0]
            if isinstance(right, ast.Name):
                key = (node.left.id, type(node.ops[0]), right.id)
                # Exact comparisons can discard the true support face when its
                # squared plane distance rounds just outside the running bound.
                # This slack is in m^2 (about 2.5e-14 m at 2 mm penetration).
                if key in {
                    ("lower2", ast.Gt, "upper2"),
                    ("dist2", ast.LtE, "upper2"),
                    ("dist2", ast.GtE, "lower2"),
                }:
                    slack = ast.Call(
                        ast.Attribute(ast.Name("wp", ast.Load()), "float64", ast.Load()),
                        [ast.Constant(1e-16)],
                        [],
                    )
                    op = ast.Sub() if right.id == "lower2" else ast.Add()
                    node.comparators[0] = ast.BinOp(right, op, slack)
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        scalar_constants = {
            "FLOAT_MIN",
            "FLOAT_MAX",
            "MINVAL",
            "MINVAL2",
            "MAXVAL",
            "MAXVAL2",
            "MIN_DIST2",
            "MIN_DIST3",
            "MIN_DIST4",
            "MIN_EPATOL",
            "FACE_TOL",
            "EDGE_TOL",
            "INTERSECT_TOL",
        }
        if (
            not self.in_function
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in scalar_constants
        ):
            if node.targets[0].id == "MIN_EPATOL":
                node.value = ast.Constant(1e-10)
            if self.polytope_floor is not None and node.targets[0].id in {
                "MIN_DIST2",
                "MIN_DIST3",
                "MIN_DIST4",
            }:
                node.value = ast.Constant(self.polytope_floor)
            node.value = ast.Call(
                ast.Attribute(ast.Name("wp", ast.Load()), "float64", ast.Load()), [node.value], []
            )
        return node


def load_precision_module():
    text = GJK_SOURCE.read_text()
    prefix = ast.parse(
        "import math\nfrom typing import Tuple\nimport warp as wp\n"
        "mat43=wp.types.matrix(shape=(4,3),dtype=wp.float64)\n"
        "mat63=wp.types.matrix(shape=(6,3),dtype=wp.float64)\n"
    )
    nodes = []
    for node in ast.parse(text).body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("mujoco_warp")
        ):
            if any(a.name in ["mat43", "mat63"] for a in node.names):
                continue
        nodes.append(node)
    tree = ast.Module(body=[*prefix.body, *nodes], type_ignores=[])
    tree = DoublePrecision(POLYTOPE_FLOOR).visit(tree)
    ast.fix_missing_locations(tree)
    license_header = text[: text.index("import math")]
    generated = (
        license_header
        + "# Generated FP64 specialization; EPA distance/visibility floors are 1e-10/1e-16.\n"
        + ast.unparse(tree)
        + "\n"
    )
    digest = hashlib.sha256(generated.encode()).hexdigest()[:16]
    name = f"leanretarget_lean_ik_gjk64_{digest}"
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
