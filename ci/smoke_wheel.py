"""Compile a program using the installed wheel."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

from atlas_mlir import toolchain


def main():
    assert not os.environ.get('ATLAS_OOT_BIN_DIR')
    assert not os.environ.get('PYTHONPATH')
    assert 'site-packages' in str(toolchain.bin_dir())
    assert 'site-packages' in str(toolchain.data_root())
    with tempfile.TemporaryDirectory() as tmp:
        check_compilation(Path(tmp))


def check_compilation(root):
    machine = root / 'machine.mlir'
    fixture = toolchain.data_root() / 'test/examples/virtual_fp8_two_layer_mlp.mlir'
    toolchain.run([toolchain.bin_dir() / 'atlas-opt', fixture,
                   '--atlas-compile', '-o', machine], 'installed compiler')
    emitted = toolchain.run([toolchain.bin_dir() / 'atlas-emit', machine], 'installed emitter')
    words = emitted.splitlines()
    assert words and all(len(word) == 8 for word in words)
    assert all(0 <= int(word, 16) <= 0xffffffff for word in words)
    assert any(int(word, 16) for word in words)


if __name__ == '__main__':
    main()
