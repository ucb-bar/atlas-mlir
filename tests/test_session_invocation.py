"""Bind composed invocations to the exact compiler and evaluator files."""

import pytest

from atlas_mlir.deploy import Refusal, digest
from atlas_mlir.deployment_gate import SessionInvocation


def test_session_rejects_changed_program_or_evaluator(tmp_path):
    program = tmp_path / "program.json"
    evaluator = tmp_path / "oracle.py"
    program.write_text('{"inputs_sha256": []}')
    evaluator.write_text("# source checkpoint evaluator")
    files = {str(path): digest(path) for path in (program, evaluator)}
    session = SessionInvocation(program, (), files, evaluator)
    compiled = {"mixed_sha256": files[str(program)]}
    session.verify(compiled)
    with pytest.raises(Refusal, match="session identity"):
        session.verify({"mixed_sha256": "a different program"})
    wrong_input = SessionInvocation(program, (("i64", (1,), bytes(8)),), files, evaluator)
    with pytest.raises(Refusal, match="session input bytes"):
        wrong_input.verify(compiled)
    evaluator.write_text("# a different evaluator")
    with pytest.raises(Refusal, match="hash drift"):
        session.verify(compiled)
