"""Native recipe choices are explicit, validated and bound to compilation identity."""

from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import pytest

from atlas_mlir_native.options import (
    CodegenOptions,
    codegen_options,
    current_codegen_options,
    options_from_args,
)

RECIPE_DEFAULTS = {
    "native_pipeline": "mandatory",
    "adjacent_patterns": "",
    "exponent_page_cache": False,
    "staging_storage": "dram",
    "looped_operand_reuse": "ordered",
    "quantized_operand_reuse": "ordered",
    "exact_binary_lane_groups": False,
    "exact_binary_vector_preflight": False,
    "exact_cast_vector_preflight": False,
    "static_quantizer_sizing": False,
    "exact_binary_routes": False,
    "capture_postspill": False,
    "kernel_library": False,
}
HISTORICAL_DEFAULT_RECORD = {
    "reduction_unroll": "auto",
    "program_size_limit_bytes": None,
    "tuning_profile": None,
    "io_memory_bytes": None,
}
RECIPE_VARIANTS = [
    ("native_pipeline", "optimized"),
    ("adjacent_patterns", "cast,binary"),
    ("exponent_page_cache", True),
    ("staging_storage", "vmem"),
    ("staging_storage", "vmem-inputs"),
    ("looped_operand_reuse", "resident-a"),
    *[("quantized_operand_reuse", policy) for policy in (
        "row-cache", "prefix-cache", "wide-cache", "paired-cache", "panel-cache",
    )],
    ("exact_binary_lane_groups", True),
    ("exact_binary_vector_preflight", True),
    ("exact_cast_vector_preflight", True),
    ("static_quantizer_sizing", True),
    ("exact_binary_routes", True),
    ("capture_postspill", True),
    ("kernel_library", True),
]

# Fields without a command-line switch: only the optimized-pipeline follow-up selects them.
UNSWITCHED = {"adjacent_patterns", "exponent_page_cache", "exact_binary_lane_groups", "exact_binary_vector_preflight",
              "exact_cast_vector_preflight", "static_quantizer_sizing", "exact_binary_routes", "capture_postspill",
              "kernel_library", "device_kv_quantizer"}
CLI_VARIANTS = [(name, value) for name, value in RECIPE_VARIANTS if name not in UNSWITCHED]


def test_recipe_defaults_are_explicit_and_roundtrip_without_arguments():
    options = options_from_args(Namespace())
    assert options == CodegenOptions()
    assert {name: getattr(options, name) for name in RECIPE_DEFAULTS} == RECIPE_DEFAULTS
    assert options.identity_record() == HISTORICAL_DEFAULT_RECORD
    assert CodegenOptions(**options.identity_record()) == options


def test_all_recipe_variants_partition_actual_materialization_cache_keys():
    from merlin.compiler.build.materialization import MaterializationCache, materialization_key
    from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType

    tensor = TensorType((32,), "bf16", "raw-bit-pattern")
    source = KernelRequest(
        nodes=(SemanticNode("input", "input", (), tensor, effect="input"),),
        outputs=("input",), output_storages=("external",),
        input_storages=(("input", "external"),), target_identity="recipe-test-target",
    )
    options = [CodegenOptions(), *[replace(CodegenOptions(), **{name: value}) for name, value in RECIPE_VARIANTS]]
    keys = [materialization_key(
        source, target_choice={"provider": "recipe-test"}, options=selected,
        compilation_identity={"snapshot": "fixed", "toolchain": "fixed"},
    ) for selected in options]
    historical_key = materialization_key(
        source, target_choice={"provider": "recipe-test"},
        options=SimpleNamespace(identity_record=lambda: HISTORICAL_DEFAULT_RECORD),
        compilation_identity={"snapshot": "fixed", "toolchain": "fixed"},
    )
    assert keys[0] == historical_key
    assert len({key.digest for key in keys}) == len(keys)
    assert len({key.identity for key in keys}) == len(keys)
    cache = MaterializationCache("recipe-test")
    for index, key in enumerate(keys):
        assert cache.get(key) is None
        cache.put(key, index)
    assert [cache.get(key) for key in keys] == list(range(len(keys)))


@pytest.mark.parametrize(("name", "value"), RECIPE_VARIANTS)
def test_each_recipe_choice_changes_only_its_identity_entry_and_restores_context(name, value):
    original = current_codegen_options()
    baseline = CodegenOptions().identity_record()
    selected = replace(CodegenOptions(), **{name: value})
    assert selected.identity_record() == {**baseline, name: value}
    assert options_from_args(Namespace(**{name: value})) == selected
    assert CodegenOptions(**selected.identity_record()) == selected
    with codegen_options(selected):
        assert getattr(current_codegen_options(), name) == value
    assert current_codegen_options() is original


@pytest.mark.parametrize("name", [name for name, default in RECIPE_DEFAULTS.items() if type(default) is bool])
@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_recipe_booleans_reject_non_boolean_values(name, value):
    with pytest.raises(ValueError, match=name):
        CodegenOptions(**{name: value})


@pytest.mark.parametrize("name", [
    "native_pipeline", "staging_storage", "looped_operand_reuse", "quantized_operand_reuse",
])
@pytest.mark.parametrize("value", ["", "unknown", None, True, 1])
def test_recipe_enums_reject_unknown_values(name, value):
    with pytest.raises(ValueError, match=name):
        CodegenOptions(**{name: value})


@pytest.mark.parametrize("value", [None, True, 1, [], {}])
def test_adjacent_patterns_requires_a_string(value):
    with pytest.raises(ValueError, match="adjacent_patterns"):
        CodegenOptions(adjacent_patterns=value)
