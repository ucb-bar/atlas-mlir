"""Simulator address budgets must remain distinct from physical placements."""

import pytest

from atlas_mlir_native.soc import development_ddr, deployment_ddr


def test_development_budget_respects_dma_aperture_and_leaves_board_unchanged():
    profile = dict(backend='penguin-perfmodel', model_commit='a' * 40,
                   model_binary_sha256='b' * 64, capacity_bytes=2 << 30)
    assert development_ddr(profile).end == 0x100000000
    assert deployment_ddr({})[0].capacity_bytes == 1 << 30
    with pytest.raises(ValueError, match='32-bit Atlas DMA aperture'):
        development_ddr({**profile, 'capacity_bytes': (2 << 30) + 1})
    with pytest.raises(ValueError, match='incomplete FireSim'):
        deployment_ddr({'target_memory': profile})
    with pytest.raises(ValueError, match='invalid development model identity'):
        development_ddr({**profile, 'model_binary_sha256': 'unknown'})
