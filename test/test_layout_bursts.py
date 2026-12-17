"""Exercise physical transport, including tails and singleton dimensions."""
import numpy as np
import pytest

from atlas_mlir_native.layout_transport import (
    _segment, aligned_permutation_segment, transfer_dma_bytes, virtual_transfers,
)
from atlas_mlir_native.native_support import DRAM_BASE
from atlas_mlir_native.restoration_budget import instruction_bound
from atlas_test_fixtures.compile import compile_fixture
from penguin_application import execute


@pytest.mark.parametrize("width", [96, 160, 768, 4240, 4112, 8192])
@pytest.mark.parametrize("pipeline", ["mandatory", "optimized"])
def test_transposed_bursts_keep_bytes_and_guards(tmp_path, width, pipeline):
    shape = (2, 1, 3, width)
    segment = aligned_permutation_segment(shape, (3, 2, 1, width), (2, 0, 1, 3))
    data = np.arange(np.prod(shape), dtype="<u2").reshape(shape)
    expected = data.transpose(2, 0, 1, 3).tobytes()
    base = DRAM_BASE
    output = base + data.nbytes
    virtual = virtual_transfers([segment], input_addresses=[base], output_address=output,
                                output_bytes=data.nbytes, io_memory_base=base)
    machine, program = compile_fixture(virtual, pipeline=pipeline)
    assert instruction_bound(virtual, machine, program)["admitted"]
    guard = b"\xa5" * 64
    initial = guard + data.tobytes() + bytes(data.nbytes) + guard
    actual, stats = execute(program, bytearray(initial), base - 64, tmp_path / "model")
    assert actual == guard + data.tobytes() + expected + guard
    assert stats["dram_read_bytes"] == stats["dram_write_bytes"] == data.nbytes
    assert transfer_dma_bytes([segment]) == 2 * data.nbytes


def test_singleton_stride_cannot_force_a_scalar_transfer():
    segment = _segment(0, (2, 1, 32), (64, 5, 2), (64, 7, 2), 0, 0, 2)
    assert segment["mode"] == "dma" and segment["block_bytes"] == 128
    with pytest.raises(ValueError, match="change in dense byte order"):
        aligned_permutation_segment((32, 32, 1), (1, 32, 32), (2, 0, 1))
    with pytest.raises(ValueError, match="aligned DMA"):
        aligned_permutation_segment((2, 3, 7), (3, 2, 7), (1, 0, 2))
