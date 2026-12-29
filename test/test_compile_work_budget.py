"""Tool guards abort; counted refusals are classified separately from bugs."""
import subprocess
from unittest.mock import patch

import pytest
from atlas_test_fixtures.native_support import _run
from atlas_mlir_native import work_budget
from merlin.compiler.semantic.target_binding import NativeCompilationError


def test_counted_exhaustion_keeps_resource_limit_status():
    error = work_budget.CountedWorkExhausted('counted work exhausted')
    assert isinstance(error, NativeCompilationError)
    assert error.status == 'resource_limit'
    assert error.reason == 'counted work exhausted'


def test_hang_detector_is_internal_error():
    with patch('subprocess.run', side_effect=subprocess.TimeoutExpired(['atlas-opt'], 600)) as run:
        with pytest.raises(NativeCompilationError) as caught:
            _run(['atlas-opt', '-'], input_text='module {}')
    assert caught.value.status == 'compile_error'
    assert 'internal error' in caught.value.reason
    assert run.call_args.kwargs['timeout'] == work_budget.TOOL_HANG_GUARD_SECONDS
    assert run.call_args.args[0] == ['atlas-opt', '-']


@pytest.mark.parametrize('stderr,status', [
    ('Atlas work budget exhausted: register-allocation', 'resource_limit'),
    ('Atlas process work budget exhausted: virtual-scheduling', 'resource_limit'),
    ('spill rewrite work limit reached (budget=spill-atlas-virtual.max-spills)', 'resource_limit'),
    ('invalid operation', 'compile_error'),
])
def test_refusal_classification(stderr, status):
    with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 1, '', stderr)):
        with pytest.raises(NativeCompilationError) as caught:
            _run(['atlas-opt', '-'], input_text='module {}')
    assert caught.value.status == status
    assert isinstance(caught.value, work_budget.CountedWorkExhausted) == (status == 'resource_limit')
    assert stderr in caught.value.reason
