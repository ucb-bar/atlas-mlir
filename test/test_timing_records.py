"""Timing instrumentation must preserve strict numerical UART checks."""
import pytest
from atlas_mlir.chiprunner.kit_manifest import console_errors
from atlas_mlir.chiprunner.run_kit import NumericalError, step_hashes


def test_timing_pair_preserves_output_validation():
    digest = 'a' * 64
    rows = [dict(id='output_0', role='output')]
    manifest = dict(expected_hashes=[dict(name='output_0', role='output', sha256=digest)])
    status = 'ATLAS STATUS 0 CYCLES 100\n'
    timing = ('ATLAS DEVICE STARTS 2 CYCLES 70 RETIRED 30 HOST 1 MAX 40\n'
              'ATLAS PHASES CLEAR 9 BIND 4 LOAD 3 LOADS 1 WORDS 4 REUSES 1 START 2 WAIT 10 IN 1 INBYTES 8 OUT 1 OUTBYTES 8\n')
    tail = f'ATLAS HASH output_0 output {digest}\nATLAS COMPLETE\n'
    for text in (status + tail, status + timing + tail):
        assert step_hashes(rows, text, 'ATLAS') == dict(output_0=digest)
        assert console_errors(manifest, text.encode(), 'ATLAS') == []
    for text in (status + timing + timing + tail,
                 status + timing.replace('WAIT 10', 'WAIT -1') + tail,
                 status + timing + tail.replace(digest, 'b' * 64),
                 status + timing + tail.replace('ATLAS HASH output_0 output ' + digest + '\n', '')):
        assert console_errors(manifest, text.encode(), 'ATLAS')
    with pytest.raises(NumericalError):
        step_hashes(rows, status + timing + timing + tail, 'ATLAS')
