"""Installed tool smoke must reject a compiler that only starts successfully."""
from pathlib import Path
import runpy
from unittest.mock import Mock, patch

import pytest
from atlas_mlir import toolchain


def test_installed_smoke_compiles_before_capture():
    smoke = runpy.run_path(str(Path(__file__).parents[1] / 'ci/smoke_wheel.py'))
    namespace = smoke['main'].__globals__
    namespace['check_quantized'] = lambda root, **options: None
    def run(command, step):
        if '--atlas-compile' in command:
            raise toolchain.ToolFailure('compilation failed')
        return ''
    with patch.object(toolchain, 'bin_dir', return_value=Path('/site-packages/bin')), \
         patch.object(toolchain, 'data_root', return_value=Path('/site-packages/share')), \
         patch.object(toolchain, 'run', side_effect=run), \
         patch.dict('os.environ', {}, clear=True), \
         pytest.raises(toolchain.ToolFailure, match='compilation failed'):
        # Capture already records provenance in its worker.
        namespace['environment_record'] = lambda **options: None
        smoke['main']([])


@pytest.mark.parametrize('image', ['', '123\n', 'zzzzzzzz\n', '00000000\n'])
def test_installed_smoke_rejects_invalid_image(tmp_path, image):
    smoke = runpy.run_path(str(Path(__file__).parents[1] / 'ci/smoke_wheel.py'))
    with patch.object(toolchain, 'run', return_value=image), \
         patch.object(toolchain, 'data_root', return_value=tmp_path), \
         patch.object(toolchain, 'bin_dir', return_value=tmp_path), \
         pytest.raises((AssertionError, ValueError)):
        smoke['check_compilation'](tmp_path)


def test_wheel_job_qualifies_the_retained_cli_with_capture_extra():
    workflow = (Path(__file__).parents[1] / '.github/workflows/package.yml').read_text()
    assert '[capture]' in workflow
    assert 'smoke_wheel.py" --legacy' in workflow


    smoke = runpy.run_path(str(Path(__file__).parents[1] / 'ci/smoke_wheel.py'))
    namespace = smoke['main'].__globals__
    namespace['run'] = cli = Mock()
    namespace['check_compilation'] = Mock()
    namespace['check_quantized'] = build = Mock()
    with patch.object(toolchain, 'bin_dir', return_value=Path('/site-packages/bin')), \
         patch.object(toolchain, 'data_root', return_value=Path('/site-packages/share')), \
         patch.dict('os.environ', {}, clear=True):
        smoke['main'](['--legacy'])
    cli.assert_called_once_with('atlascc', 'doctor', '--capture')
    assert build.call_args.kwargs == {'legacy': True}
