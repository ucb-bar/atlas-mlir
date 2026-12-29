"""Resolve imports at every depth, including literal import_module and Python -m calls.

File-based loaders (spec_from_file_location) use runtime paths and are outside
this check. Their callers authenticate the selected source files.
"""
import ast
import importlib
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = {
    ("mlc.backends", "cosim_atlas"): "Arc cosimulation installation",
    ("composed_tcl", "TclTransport"): "atlascc staged script",
}
LOCAL = {"atlas_mlir": "python", "atlas_mlir_native": "python", "atlas_m2m_adapter": "adapter"}


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            for alias in node.names:
                yield node, module, alias.name
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            if getattr(func, "attr", getattr(func, "id", None)) == "import_module":
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    yield node, arg.value, None
        elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
            program, flag, name = node.elts[:3]
            if (getattr(flag, "value", None) == "-m" and isinstance(name, ast.Constant)
                    and ast.unparse(program) in ("sys.executable", "interpreter", "python", "'python'", "'python3'")):
                yield node, name.value, None


def resolve(module, name, root):
    target = importlib.import_module(module)
    if name and name != "*" and not hasattr(target, name):
        target = importlib.import_module(f"{module}.{name}")
    package = module.partition(".")[0]
    if package in LOCAL:
        directory = root / LOCAL[package] / package
        if not target.__file__ or not Path(target.__file__).resolve().is_relative_to(directory):
            raise ImportError(f"{module} resolved outside {directory}")


def check(root, *, external=EXTERNAL):
    unused = set(external)
    failures = []
    for directory in ("python", "tools", "adapter"):
        for path in sorted((root / directory).rglob("*.py")):
            package = ".".join(path.relative_to(root if directory == "tools" else root / directory).parent.parts)
            tree = ast.parse(path.read_bytes(), filename=str(path))
            nested = {n for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                      for n in ast.walk(f)}
            for node, module, name in imports(tree):
                where = f"{path.relative_to(root)}:{node.lineno} {module}"
                if name:
                    where += f".{name}"
                if node in nested:
                    where += " (nested)"
                if (module, name) in external:
                    unused.discard((module, name))
                    continue
                try:
                    module = importlib.util.resolve_name(module, package)
                    resolve(module, name, root)
                except Exception as error:
                    failures.append(f"{where}: {error}")
    return failures + [f"unused external import {entry}" for entry in sorted(unused)]


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / folder) for folder in
                    ("python", "adapter", "tools", "python/atlas_mlir/exactness", "python/atlas_mlir/chiprunner", ".")]
    from atlas_mlir.torchao import activate

    activate()
    errors = check(ROOT)
    if errors:
        raise SystemExit("\n".join(errors))
    print("All Python imports resolved")
