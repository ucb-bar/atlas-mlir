"""Installed tool smoke must reject a compiler that only starts successfully."""
from pathlib import Path
import runpy
from unittest.mock import patch

import pytest
from atlas_mlir import toolchain


def test_installed_smoke_compiles_before_capture():
    smoke = runpy.run_path(str(Path(__file__).parents[1] / 'ci/smoke_wheel.py'))
    namespace = smoke['main'].__globals__
    namespace['check_quantized'] = lambda root: None
    def run(command, step):
        if '--atlas-compile' in command:
            raise toolchain.ToolFailure('compilation failed')
        return ''
    with patch.object(toolchain, 'PACKAGE', Path('/site-packages/atlas_mlir')), \
         patch.object(toolchain, 'bin_dir', return_value=Path('/site-packages/bin')), \
         patch.object(toolchain, 'data_root', return_value=Path('/site-packages/share')), \
         patch.object(toolchain, 'run', side_effect=run), \
         patch.dict('os.environ', {}, clear=True), \
         pytest.raises(toolchain.ToolFailure, match='compilation failed'):
        # Capture already records provenance in its worker.
        namespace['environment_record'] = lambda **options: None
        smoke['main']()


@pytest.mark.parametrize('image', ['', '123\n', 'zzzzzzzz\n', '00000000\n'])
def test_installed_smoke_rejects_invalid_image(tmp_path, image):
    smoke = runpy.run_path(str(Path(__file__).parents[1] / 'ci/smoke_wheel.py'))
    with patch.object(toolchain, 'run', return_value=image), \
         patch.object(toolchain, 'data_root', return_value=tmp_path), \
         patch.object(toolchain, 'bin_dir', return_value=tmp_path), \
         pytest.raises((AssertionError, ValueError)):
        smoke['check_compilation'](tmp_path)
