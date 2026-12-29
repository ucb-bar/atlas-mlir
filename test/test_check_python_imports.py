"""An unreachable import still has to resolve against the selected stack."""
import pytest

from check_python_imports import check


@pytest.mark.parametrize("statement", [
    "import merlin.no_such_module",
    "from merlin.compiler.interface.tiles import no_such_name",
    "from .missing import value",
    "importlib.import_module('merlin.no_such_module')",
    "[sys.executable, '-m', 'merlin.no_such_module']",
])
def test_local_tool_import(tmp_path, statement):
    tools = tmp_path / "tools"
    tools.mkdir()
    script = tools / "probe.py"
    script.write_text("def never_called():\n    import json\n")
    assert check(tmp_path, external={}) == []
    script.write_text(f"def never_called():\n    {statement}\n")
    failure, = check(tmp_path, external={})
    assert failure.startswith("tools/probe.py:2 ") and "(nested)" in failure
