"""Atlas options stay out of the generic ones."""
from dataclasses import fields
from atlas_mlir_native.options import CodegenOptions
from merlin.compiler.semantic.codegen import CodegenOptions as GenericOptions

def test_generic_options_do_not_contain_atlas_choices():
    atlas = {field.name for field in fields(CodegenOptions)} - {field.name for field in fields(GenericOptions)}
    assert {"native_pipeline", "application_deployment"} <= atlas
