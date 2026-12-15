"""Fixtures shared by the VPU row tests: penguin's pinned rtl-math and the admitted-word filter."""
import os

import numpy as np
import pytest


@pytest.fixture(scope="session")
def penguin_rules():
    from atlas_mlir_native.reference_eval import device

    root = os.environ.get("ATLAS_PENGUIN_ROOT")
    assert root, "ATLAS_PENGUIN_ROOT must name the pinned penguin-perfmodel checkout"
    return {"reference_model_revision": device.MODEL_REVISION, "numerics": "rtl", "reference_model_root": root}


@pytest.fixture(scope="session")
def rtl(penguin_rules):
    """penguin's rtl-math with every table a family row names."""
    from atlas_mlir_native.families import FAMILIES
    from atlas_mlir_native.reference_eval import placed_device as placed

    return placed._rtl(penguin_rules, tuple({name for row in FAMILIES for name in placed._row_tables(row.sequence)}))


@pytest.fixture(scope="session")
def admitted():
    """keep(function, words): the rows of `words` that `function` admits (placed_device's guards), by bisection."""
    def keep(function, words):
        try:
            function(words)
            return words
        except ValueError:
            if len(words) == 1:
                return words[:0]
            half = len(words) // 2
            return np.concatenate([keep(function, words[:half]), keep(function, words[half:])])
    return keep
