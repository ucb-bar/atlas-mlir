"""select(keep, scores, finite sentinel) -> row softmax: recognition, proof, C preparation."""

import ctypes
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import pytest
from atlas_mlir_native.row_softmax import ROWSPAN80_DOMAIN, SOFTMAX_DOMAIN
from atlas_mlir_native.select_masked_softmax import (
    SELECT_KEEP_MASK_POLICY,
    prove_sentinel_exclusion,
    recognize_select_keep_masked_row_softmax,
    render_select_keep_inputs,
)
from atlas_mlir_native.softmax_precision import input_spec, lower_semantic_softmax
from merlin.semantic_compiler.linalg_bridge import LinalgBridgeError
from merlin.semantic_compiler.model import (
    ConstantBinding,
    IndexMap,
    SemanticNode,
    TensorType,
    pointwise_identity_maps,
)

FLT_MAX_NEG = "ffff7fff"  # little-endian bytes of 0xff7fffff


def _source_graph(shape):
    from merlin.semantic_compiler.model import KernelRequest

    rank = len(shape)
    full, row, column = (
        TensorType(extent, "f32", "raw-bit-pattern") for extent in (shape, shape[:-1], (*shape[:-1], 1))
    )
    identity = pointwise_identity_maps(rank, 1)[0]
    prefix = IndexMap(rank, identity.coefficients[:-1], (0,) * (rank - 1))
    reduce_maps = (identity, prefix, prefix)
    broadcast = (identity, IndexMap(rank, (*identity.coefficients[:-1], (0,) * rank), (0,) * rank), identity)
    max_attrs = (
        ("axis", rank - 1),
        ("reduction_order", "unresolved"),
        ("numeric_semantics", "source-f32-maximum-unqualified-v1"),
        ("scalar_operand_order", "input-accumulator"),
    )
    sum_attrs = (
        ("axis", rank - 1),
        ("reduction_order", "unresolved"),
        ("numeric_semantics", "source-f32-add-unqualified-v1"),
        ("scalar_add_order", "input-accumulator"),
    )
    nodes = (
        SemanticNode("scores", "input", (), full, effect="input"),
        SemanticNode("min_seed", "constant", (), row, effect="constant"),
        SemanticNode("maximum", "source_f32_reduce_max_unqualified", ("scores", "min_seed"), row, max_attrs,
                     index_maps=reduce_maps),
        SemanticNode("max_view", "reshape", ("maximum",), column),
        SemanticNode("shifted", "f32_sub", ("scores", "max_view"), full,
                     (("numeric_semantics", "ieee754-f32-sub-rne-v1"),), index_maps=broadcast),
        SemanticNode("exponential", "source_f32_exp_unqualified", ("shifted",), full,
                     (("numeric_semantics", "source-f32-exp-unqualified-v1"),),
                     index_maps=pointwise_identity_maps(rank, 1)),
        SemanticNode("zero_seed", "constant", (), row, effect="constant"),
        SemanticNode("total", "source_f32_reduce_add_unqualified", ("exponential", "zero_seed"), row, sum_attrs,
                     index_maps=reduce_maps),
        SemanticNode("sum_view", "reshape", ("total",), column),
        SemanticNode("result", "f32_div", ("exponential", "sum_view"), full,
                     (("numeric_semantics", "ieee754-f32-div-rne-v1"),), index_maps=broadcast),
    )
    count = prod(shape[:-1])
    return KernelRequest(
        nodes,
        ("result",),
        ("external",),
        (("scores", "external"),),
        "atlas",
        constants=(
            ConstantBinding("min_seed", "f32-le-raw", "000080ff" * count),
            ConstantBinding("zero_seed", "f32-le-raw", "00000000" * count),
        ),
    )


def select_keep_graph(shape=(1, 3, 4, 7), *, sentinel_hex=FLT_MAX_NEG, reversed_polarity=False,
                      keep_offset=0, escape=False, mask_dtype="i1"):
    """Mirror SmolVLA: keep [1,1,Q,K] broadcast over heads, scalar sentinel broadcast."""
    from atlas_mlir_native.binding import TARGET_IDENTITY

    source = _source_graph(shape)
    rank = len(shape)
    full = source.node("scores").type
    identity = pointwise_identity_maps(rank, 1)[0]
    keep_shape = (shape[0], 1, *shape[2:]) if rank == 4 else shape
    keep_map = IndexMap(
        rank,
        tuple(tuple(0 if (rank == 4 and d == 1) else row[k] for k in range(rank))
              for d, row in enumerate(identity.coefficients)),
        (0,) * (rank - 1) + (keep_offset,),
    )
    mask_type = (TensorType(keep_shape, "i1", "boolean") if mask_dtype == "i1"
                 else TensorType(keep_shape, "f32", "raw-bit-pattern"))
    keep = SemanticNode("keep", "input", (), mask_type, effect="input")
    keep_view = SemanticNode("keep_view", "gather", ("keep",), replace(mask_type, shape=shape),
                             index_maps=(keep_map, identity))
    sentinel = SemanticNode("sentinel", "constant", (), TensorType((), "f32", "raw-bit-pattern"), effect="constant")
    fill = SemanticNode("fill", "gather", ("sentinel",), full, index_maps=(IndexMap(rank, (), ()), identity))
    operands = ("keep_view", "fill", "raw_scores") if reversed_polarity else ("keep_view", "raw_scores", "fill")
    masked = SemanticNode("masked", "select", operands, full, index_maps=(identity,) * 4)
    raw = SemanticNode("raw_scores", "input", (), full, effect="input")
    core = tuple(
        replace(n, inputs=tuple("masked" if k == "scores" else k for k in n.inputs)) for n in source.nodes[1:]
    )
    extra = (SemanticNode("leak", "f32_mul", ("masked", "masked"), full,
                          (("numeric_semantics", "ieee754-f32-mul-rne-v1"),),
                          index_maps=(identity,) * 3),) if escape else ()
    return replace(
        source,
        nodes=(raw, keep, sentinel, keep_view, fill, masked, *core, *extra),
        outputs=("result", *(("leak",) if escape else ())),
        output_storages=("external", *(("external",) if escape else ())),
        input_storages=(("raw_scores", "external"), ("keep", "external")),
        constants=(*source.constants, ConstantBinding("sentinel", "f32-le-raw", sentinel_hex)),
        target_identity=TARGET_IDENTITY,
        lowering_policy="diagnostic",
    )


def test_recognizes_smolvla_keep_select_softmax():
    graph = select_keep_graph()
    region = recognize_select_keep_masked_row_softmax(graph, "result")
    assert (region.scores, region.mask, region.result, region.masked_scores) == ("raw_scores", "keep", "result", "masked")
    assert region.sentinel_bits == 0xFF7FFFFF
    assert {"masked", "keep_view", "fill"} <= set(region.computations)
    assert "sentinel" in region.initializers
    assert region.mask_shape == (1, 1, 4, 7)
    assert region.mask_map.apply((0, 2, 3, 6)) == (0, 0, 3, 6)
    assert region.record()["mask_values"] == "boolean-true-keeps-score"


@pytest.mark.parametrize("fault", ["polarity", "map", "escape", "dtype", "nonuniform"])
def test_rejects_non_equivalent_forms(fault):
    if fault == "nonuniform":
        # A full-shape constant whose values differ is not a single sentinel.
        graph = select_keep_graph()
        full = graph.node("fill").type
        fill = SemanticNode("fill", "constant", (), full, effect="constant")
        values = "ffff7fff" * (prod(full.shape) - 1) + "0000803f"
        graph = replace(
            graph,
            nodes=tuple(fill if n.id == "fill" else n for n in graph.nodes if n.id != "sentinel"),
            constants=(*(c for c in graph.constants if c.node_id != "sentinel"),
                       ConstantBinding("fill", "f32-le-raw", values)),
        )
    else:
        graph = select_keep_graph(
            reversed_polarity=fault == "polarity",
            keep_offset=1 if fault == "map" else 0,
            escape=fault == "escape",
            mask_dtype="f32" if fault == "dtype" else "i1",
        )
    with pytest.raises((ValueError, KeyError)):
        recognize_select_keep_masked_row_softmax(graph, "result")


@pytest.mark.parametrize("sentinel_hex", ["0000807f", "000080ff", "000080bf", "0000c0ff", "00000000"])
def test_sentinel_proof_rejects_inf_nan_small_and_nonnegative(sentinel_hex):
    graph = select_keep_graph(sentinel_hex=sentinel_hex)
    with pytest.raises(LinalgBridgeError):
        lower_semantic_softmax(graph, allow_masked=True, allow_select_keep=True, score_domain=ROWSPAN80_DOMAIN)


def test_sentinel_proof_record_for_flt_max():
    for domain in (SOFTMAX_DOMAIN, ROWSPAN80_DOMAIN):
        proof = prove_sentinel_exclusion(0xFF7FFFFF, input_spec(domain))
        assert proof["policy"] == SELECT_KEEP_MASK_POLICY
        assert proof["largest_shifted_excluded_argument"] <= -128
    # A sentinel just above every admitted score is not excluded.
    with pytest.raises(ValueError, match="below every admitted score"):
        prove_sentinel_exclusion(struct.unpack("<I", struct.pack("<f", -100.0))[0], input_spec(ROWSPAN80_DOMAIN))


def test_lowering_records_explicit_polarity_and_nonempty_policy():
    graph = select_keep_graph()
    precision = lower_semantic_softmax(graph, allow_masked=True, allow_select_keep=True,
                                       score_domain=ROWSPAN80_DOMAIN)
    assert precision.request.nodes[-1].op == "masked_softmax"
    (mask_row,) = [row for row in precision.boundary_conversions if row.get("direction") == "mask_to_keep"]
    assert mask_row["policy"] == SELECT_KEEP_MASK_POLICY
    assert mask_row["mask_semantics"] == "true-keeps-score"
    assert mask_row["admitted_i1_codes"] == [0, 1]
    assert mask_row["all_masked_rows"] == "rejected_before_region_device_io"
    assert mask_row["sentinel_proof"]["sentinel_f32_bits"] == "0xff7fffff"
    # The existing additive route does not silently accept this pattern.
    with pytest.raises(LinalgBridgeError):
        lower_semantic_softmax(graph, allow_masked=True, score_domain=ROWSPAN80_DOMAIN)


FLT_MAX_NEG_VALUE = np.float32(-np.finfo(np.float32).max)


def _source_semantics(scores, keep, sentinel=FLT_MAX_NEG_VALUE):
    masked = np.where(keep, scores, sentinel).astype(np.float32)
    shifted = (masked - masked.max(axis=-1, keepdims=True)).astype(np.float32)
    exponent = np.exp(shifted).astype(np.float32)
    return (exponent / exponent.sum(axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)


def test_source_semantics_give_exact_zero_for_excluded_and_uniform_for_empty_rows():
    rng = np.random.default_rng(5)
    scores = rng.uniform(-128, 128, size=(4, 33)).astype(np.float32)
    keep = rng.random((4, 33)) < 0.5
    keep[:, 0] = True
    probabilities = _source_semantics(scores, keep)
    assert np.all(probabilities[~keep] == 0) and not np.signbit(probabilities[~keep]).any()
    kept = np.where(keep, scores, -np.inf).astype(np.float32)
    reference = np.exp(kept - kept.max(axis=-1, keepdims=True))
    reference /= reference.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(probabilities, reference, rtol=2e-6, atol=0)
    empty = _source_semantics(scores[:1], np.zeros((1, 33), bool))
    assert np.all(empty == np.float32(1 / 33))  # why empty rows are rejected, not zeroed


@pytest.fixture(scope="module")
def prepare_library():
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("host C compiler unavailable")
    graph = select_keep_graph((1, 2, 3, 5))
    region = recognize_select_keep_masked_row_softmax(graph, "result")
    helpers = render_select_keep_inputs(region, input_spec(ROWSPAN80_DOMAIN), b"\x00\xc2", "sk")
    root = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    source = root / "prepare.c"
    source.write_text(
        "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n" + helpers
        + "\nint sk_entry(const float *s,const void *m,uint8_t *e,uint8_t *k){return sk_prepare(s,m,e,k);}\n"
    )
    library = root / "libprepare.so"
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-shared",
                    "-fPIC", str(source), "-o", str(library)], check=True, capture_output=True)
    handle = ctypes.CDLL(str(library))
    yield handle, region
    shutil.rmtree(root)


def _run(handle, scores, keep):
    count = scores.size
    encoded = (ctypes.c_uint8 * (2 * count))()
    keep_out = (ctypes.c_uint8 * (2 * count))()
    status = handle.sk_entry(
        scores.astype("<f4").ctypes.data_as(ctypes.c_void_p),
        keep.astype(np.uint8).ctypes.data_as(ctypes.c_void_p),
        encoded,
        keep_out,
    )
    return status, np.frombuffer(bytes(encoded), "<u2"), np.frombuffer(bytes(keep_out), "<u2")


def test_c_preparation_encodes_only_kept_scores(prepare_library):
    handle, region = prepare_library
    rng = np.random.default_rng(11)
    scores = rng.uniform(-8, 8, size=region.shape).astype(np.float32)
    keep = (rng.random(region.mask_shape) < 0.6)
    keep[..., 0] = True
    full_keep = np.broadcast_to(keep, region.shape)
    scores[~full_keep] = np.nan  # excluded values never influence the source result
    status, encoded, keep_codes = _run(handle, scores, keep)
    assert status == 0
    flat_keep = full_keep.reshape(-1)
    assert np.all(keep_codes[flat_keep] == 0x3F80) and np.all(keep_codes[~flat_keep] == 0)
    assert np.all(encoded[~flat_keep] == 0xC200)
    expected = (scores.reshape(-1)[flat_keep].view("<u4") + 0x7FFF
                + ((scores.reshape(-1)[flat_keep].view("<u4") >> 16) & 1)) >> 16
    assert np.array_equal(encoded[flat_keep], expected.astype("<u2"))


@pytest.mark.parametrize("fault", ["byte", "empty", "domain"])
def test_c_preparation_rejects_invalid_masks_rows_and_scores(prepare_library, fault):
    handle, region = prepare_library
    scores = np.zeros(region.shape, np.float32)
    keep = np.ones(region.mask_shape, np.uint8)
    if fault == "byte":
        keep[0, 0, 1, 2] = 2
    elif fault == "empty":
        keep[0, 0, 2, :] = 0
    else:
        scores[0, 1, 0, 0] = 1.0e6
    status, _, _ = _run(handle, scores, keep)
    assert status == 1


def test_application_selects_one_accelerator_region_only_with_the_policy():
    import test_application_float_arithmetic as fixtures
    from atlas_mlir_native.application import AtlasApplicationAdapter
    from merlin.semantic_compiler.target_binding import NativeCompilationError
    from merlin.tests.runtime.test_unary_math_c import policy as math_policy

    base = {**fixtures.policy(), "schema": "atlas.diagnostic_application_precision.v20",
            "host_unary_math": math_policy()}
    graph = replace(select_keep_graph((1, 2, 3, 5)), target_identity=base["target_identity"])
    selected = {**base, "select_keep_masked_softmax": SELECT_KEEP_MASK_POLICY}
    adapter = AtlasApplicationAdapter(selected, original_source_sha256=selected["source_sha256"])
    (alternative,) = adapter.plan(graph).selected
    assert dict(alternative.metadata)["kind"] == "select_keep_masked_softmax"
    assert alternative.placement == "accelerator"
    try:
        plan = AtlasApplicationAdapter(base, original_source_sha256=base["source_sha256"]).plan(graph)
    except NativeCompilationError:
        pass
    else:
        assert all(dict(a.metadata)["kind"] != "select_keep_masked_softmax" for a in plan.selected)
    with pytest.raises(NativeCompilationError, match="select-keep masked softmax policy differs"):
        AtlasApplicationAdapter({**base, "select_keep_masked_softmax": "other"},
                                original_source_sha256=base["source_sha256"])


def constant_keep_graph(shape=(1, 2, 3, 5), *, empty_row=False):
    graph = select_keep_graph(shape)
    keep = graph.node("keep")
    values = np.ones(keep.type.shape, np.uint8)
    values[..., 1::2] = 0
    if empty_row:
        values[..., 1, :] = 0
    constant = SemanticNode("keep", "constant", (), keep.type, effect="constant")
    return replace(
        graph,
        nodes=tuple(constant if n.id == "keep" else n for n in graph.nodes),
        input_storages=(("raw_scores", "external"),),
        constants=(*graph.constants, ConstantBinding("keep", "i1-raw", values.tobytes().hex())),
    ), values


def test_constant_keep_mask_is_bound_and_proven_nonempty():
    graph, values = constant_keep_graph()
    precision = lower_semantic_softmax(graph, allow_masked=True, allow_select_keep=True,
                                       score_domain=ROWSPAN80_DOMAIN)
    assert precision.source_region.constant_keep == values.tobytes()
    assert "constant_keep_sha256" in precision.source_region.record()
    from atlas_mlir_native.softmax_c_source import render_source_interface

    _, source, interface, _ = render_source_interface(precision, "layer", 4096, score_domain=ROWSPAN80_DOMAIN)
    assert interface["input_count"] == 1 and interface["input_dtypes"] == ["f32"]
    assert "layer_masked_keep_constant" in source and "inputs[1]" not in source


def test_constant_keep_mask_with_empty_row_is_rejected():
    graph, _ = constant_keep_graph(empty_row=True)
    with pytest.raises(LinalgBridgeError, match="row without a kept key"):
        lower_semantic_softmax(graph, allow_masked=True, allow_select_keep=True, score_domain=ROWSPAN80_DOMAIN)


def test_constant_keep_helper_compiles_and_prepares():
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("host C compiler unavailable")
    graph, values = constant_keep_graph()
    precision = lower_semantic_softmax(graph, allow_masked=True, allow_select_keep=True,
                                       score_domain=ROWSPAN80_DOMAIN)
    helpers = render_select_keep_inputs(precision.source_region, input_spec(ROWSPAN80_DOMAIN), b"\x00\xc2", "ck")
    root = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    source = root / "constant.c"
    source.write_text(
        "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n" + helpers
        + "\nint ck_entry(const float *s,uint8_t *e,uint8_t *k){return ck_prepare(s,ck_keep_constant,e,k);}\n"
    )
    library = root / "libconstant.so"
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-shared",
                    "-fPIC", str(source), "-o", str(library)], check=True, capture_output=True)
    handle = ctypes.CDLL(str(library))
    region = precision.source_region
    scores = np.linspace(-4, 4, prod(region.shape), dtype=np.float32)
    encoded = (ctypes.c_uint8 * (2 * scores.size))()
    keep = (ctypes.c_uint8 * (2 * scores.size))()
    assert handle.ck_entry(scores.ctypes.data_as(ctypes.c_void_p), encoded, keep) == 0
    expected = np.broadcast_to(values.astype(bool), region.shape).reshape(-1)
    assert np.array_equal(np.frombuffer(bytes(keep), "<u2") == 0x3F80, expected)
    shutil.rmtree(root)
