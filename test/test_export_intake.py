"""Deployment intake binds the export wrapper prefix and admits inputs by declared dtype."""
from unittest.mock import patch

import pytest

from atlas_mlir.export_intake import admit_input_dtype, wrapper_prefix


def test_unprefixed_and_prefixed_sites_select_one_prefix():
    assert wrapper_prefix(["linear"], {"linear": {}}) == ""
    assert wrapper_prefix(["model.lm_head", "model.model.layers.0.q"], {"lm_head": {}, "model.layers.0.q": {}}) == "model."


@pytest.mark.parametrize("fx_sites,export_sites", [
    ([], {"a": {}}),
    (["x.a", "y.b"], {"a": {}, "b": {}}),
    (["xa"], {"a": {}}),
    (["a.b.c"], {"b.c": {}, "c": {}}),
])
def test_missing_or_ambiguous_prefix_refuses(fx_sites, export_sites):
    with pytest.raises(ValueError, match="one export wrapper prefix"):
        wrapper_prefix(fx_sites, export_sites)


def test_authored_host_math_binds_both_archives(tmp_path):
    import json
    import subprocess
    from atlas_mlir.deploy import digest
    from atlas_mlir.deployment_stages import authored_host_math

    handoff = tmp_path / "handoff"
    handoff.mkdir()
    phase = dict(entry="phase", rv64="phase.rv64.o", native="phase.native.o")
    (handoff / "abi.json").write_text(json.dumps(dict(host_phases=[phase])))
    for name in (phase["rv64"], phase["native"]):
        subprocess.run(["cc", "-x", "c", "-c", "-o", handoff / name, "-"], check=True, text=True,
                       input="extern float expf(float); float phase(float x) { return expf(x); }")
    contract = authored_host_math(tmp_path, tmp_path)
    assert contract["functions"] == ["expf"]
    for target in ("rv64", "x86"):
        archive = tmp_path / "host-math" / target / "libmerlin-host-math.a"
        assert contract["archives"][target] == {"path": archive, "sha256": digest(archive)}
    for path, expected in contract["reference_hashes"].items():
        assert digest(path) == expected


@pytest.mark.parametrize("dtype", ["BF16", "F32", "I64", "BOOL"])
def test_fixture_dtype_is_admitted(dtype):
    admit_input_dtype(dtype)


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
def test_float8_input_refuses_before_capture(dtype):
    with pytest.raises(ValueError, match="float8 fixture input conversion is unqualified"):
        admit_input_dtype(dtype)


def test_board_capacity_bound_counts_every_captured_weight_and_the_fixture_io(tmp_path):
    import json
    from dataclasses import replace
    from atlas_mlir.export_intake import check_board_capacity
    from atlas_mlir_native import soc

    capacity = soc.SOC.memory_region('ddr').capacity_bytes
    header = json.dumps({'__metadata__': {}, 'a': dict(dtype='U8', shape=[2], data_offsets=[0, capacity // 2]),
                         'b': dict(dtype='U8', shape=[2], data_offsets=[capacity // 2, capacity - 64])}).encode()
    weights = tmp_path / 'weights.safetensors'
    weights.write_bytes(len(header).to_bytes(8, 'little') + header)
    check_board_capacity(weights, 64)
    with pytest.raises(ValueError, match=f'DDR_CAPACITY_EXCEEDED: {capacity + 1} bytes > {capacity} bytes'):
        check_board_capacity(weights, 65)
    # The bound is the declared DDR region, not a copied constant.
    smaller = replace(soc.SOC, memory_regions=tuple(replace(region, capacity_bytes=capacity // 2)
                      if region.id == 'ddr' else region for region in soc.SOC.memory_regions))
    with patch.object(soc, 'SOC', smaller), pytest.raises(ValueError, match='DDR_CAPACITY_EXCEEDED'):
        check_board_capacity(weights, 64)
