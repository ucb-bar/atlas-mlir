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
}
HISTORICAL_DEFAULT_RECORD = {
    "reduction_unroll": "auto",
    "program_size_limit_bytes": None,
    "tuning_profile": None,
    "io_memory_bytes": None,
}
RECIPE_VARIANTS = [
    ("native_pipeline", "optimized"),
]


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


@pytest.mark.parametrize("value", ["", "unknown", None, True, 1])
def test_native_pipeline_rejects_unknown_values(value):
    with pytest.raises(ValueError, match="native_pipeline"):
        CodegenOptions(native_pipeline=value)
