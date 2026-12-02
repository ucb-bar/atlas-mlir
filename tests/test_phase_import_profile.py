"""Prevent silently disabling the source reduction order during phase import."""
import pytest
import torch

from tools.import_atlas_phase import cpu_profile, emit


def test_multithreaded_import_refuses_qualified_cpu_profile(tmp_path):
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        profile = cpu_profile()
        assert profile['threads'] == 4
        assert not profile['ordered_fp32_mean']
        with pytest.raises(ValueError, match='OMP_NUM_THREADS=1'):
            emit(tmp_path / 'source', tmp_path / 'imported', require_qualified_cpu=True)
        assert not (tmp_path / 'imported').exists()
    finally:
        torch.set_num_threads(before)


def test_single_threaded_qualified_environment_is_recorded():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        profile = cpu_profile()
        if not (profile['ordered_fp32_mean'] and profile['ordered_bf16_matvec']):
            pytest.skip('requires model2MLIR qualified PyTorch/oneDNN and CPU')
        assert cpu_profile(require=True) == profile
        assert profile['torch_git'] == torch.version.git_version
        assert profile['capability'] == 'DEFAULT'
    finally:
        torch.set_num_threads(before)
