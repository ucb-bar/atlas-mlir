"""The evaluator's identity hash covers every package module it imports."""

import ast
from pathlib import Path

import pytest

from atlas_mlir_native.reference_eval.__main__ import IMPLEMENTATION

PACKAGE = Path(__file__).resolve().parents[1] / "python/atlas_mlir_native"


def _imports(path):
    here = path.relative_to(PACKAGE).parent.parts
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                stem = [*here[:len(here) - node.level + 1], *(node.module.split(".") if node.module else ())]
            elif (node.module or "").startswith("atlas_mlir_native"):
                stem = node.module.split(".")[1:]
            else:
                continue
            for name in (None, *(alias.name for alias in node.names)):
                base = PACKAGE.joinpath(*stem, *((name,) if name else ()))
                for candidate in (base.with_suffix(".py"), base / "__init__.py"):
                    if candidate.is_file():
                        yield candidate


def _closure():
    seen, todo = set(), sorted((PACKAGE / "reference_eval").glob("*.py"))
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo.extend(_imports(path))
    return sorted(str(path.relative_to(PACKAGE)) for path in seen)


def test_identity_hashes_the_evaluator_import_closure():
    assert _closure() == sorted(IMPLEMENTATION)


@pytest.mark.parametrize("name", ("reference_eval/constant_rows.py", "reference_eval/gather_rows.py", "affine_layout.py"))
def test_bind_refuses_a_changed_evaluator_module(tmp_path, name):
    import shutil

    from atlas_mlir.deploy import Refusal, digest
    from atlas_mlir.deployment_gate import _copy_evaluator

    root = tmp_path / "package"
    for member in _closure():
        (root / member).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE / member, root / member)
    record = {"implementation_sha256": {member: digest(root / member) for member in IMPLEMENTATION}}
    assert _copy_evaluator(record, root, tmp_path / "unchanged") == record["implementation_sha256"]
    (root / name).write_bytes((root / name).read_bytes() + b"\n")
    with pytest.raises(Refusal, match="independent evaluator source changed"):
        _copy_evaluator(record, root, tmp_path / "changed")
