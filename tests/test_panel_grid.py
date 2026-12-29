"""Check the padded row-major panel mapping between logical fixtures and placed ports."""
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deploy_placed import _join, _panels, direct_ports


def _record(shape, element="bf16"):
    return SimpleNamespace(dtype=element.upper(), element=element, shape=tuple(shape), nbytes=2 * int(np.prod(shape)))


@pytest.mark.parametrize("width", [32, 50])
def test_tails_pad_with_zeros_and_crop_back(width):
    data = np.arange(5 * width, dtype=np.uint16).reshape(1, 5, width)
    tensor, port = _record(data.shape), _record((32, 32))
    ports = (port,) * ((width + 31) // 32)
    parts = _panels((data.tobytes(),), (tensor,), ports)
    grid = [np.frombuffer(p, dtype=np.uint16).reshape(32, 32).copy() for p in parts]
    matrix = np.hstack(grid)
    assert (matrix[:5, :width] == data[0]).all()
    assert not matrix[5:].any() and not matrix[:, width:].any()
    grid[-1][5:] = 7  # padded output tails carry layout values, not results
    assert _join(tuple(g.tobytes() for g in grid), (tensor,), ports) == (data.tobytes(),)


def test_ports_must_cover_the_fixture():
    with pytest.raises(Refusal, match="do not cover"):
        _panels((bytes(500),), (_record((1, 5, 50)),), (_record((32, 32)),) * 3)


def test_one_padded_panel_is_a_grid_not_an_identity():
    row, port = np.arange(32, dtype=np.uint16).reshape(1, 32), _record((32, 32))
    tensor = _record(row.shape)
    assert not direct_ports((tensor,), (port,)) and direct_ports((port,), (port,))
    panel, = _panels((row.tobytes(),), (tensor,), (port,))
    grid = np.frombuffer(panel, dtype=np.uint16).reshape(32, 32)
    assert (grid[0] == row[0]).all() and not grid[1:].any()
    result = _record((1, 2))  # one panel returns a four-byte logical result
    assert _join((grid.tobytes(),), (result,), (port,)) == (row[:, :2].tobytes(),)


def test_generated_copy_rejects_incomplete_grid():
    from atlas_mlir_native.authored_application import _split_source

    with pytest.raises(Refusal, match="do not cover"):
        _split_source(_record((1, 33)), [_record((32, 32))], [0])
