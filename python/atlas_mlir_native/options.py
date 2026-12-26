"""Atlas-owned code generation choices."""

from dataclasses import asdict, dataclass, field, fields
from .soc import SOC
from merlin.compiler.semantic.codegen import (
    IO_MEMORY_OPTIONS, CodegenOptions as GenericCodegenOptions, codegen_options, materialization_cache,
    choose_reduction_unroll, current_codegen_options as generic_current_options,
    options_from_args as generic_options_from_args,
)

NATIVE_PIPELINES = ("mandatory", "optimized")


@dataclass(frozen=True)
class CodegenOptions(GenericCodegenOptions):
    application_deployment: str | None = None
    native_pipeline: str = "mandatory"

    def __post_init__(self):
        super().__post_init__()
        if self.application_deployment not in (None, "onchip"):
            raise ValueError("application deployment must be onchip or unset")
        if self.native_pipeline not in NATIVE_PIPELINES:
            raise ValueError(f"native_pipeline must be one of {', '.join(NATIVE_PIPELINES)}")

    def identity_record(self):
        record = super().identity_record()
        if self.application_deployment is None:
            del record["application_deployment"]
        if self.native_pipeline == type(self).native_pipeline:
            del record["native_pipeline"]
        return record


_DEFAULT_OPTIONS = CodegenOptions()

def current_codegen_options():
    selected = generic_current_options()
    if isinstance(selected, CodegenOptions):
        return selected
    if selected == GenericCodegenOptions():
        return _DEFAULT_OPTIONS
    return CodegenOptions(**asdict(selected))


def options_from_args(args):
    from copy import copy
    args = copy(args)
    args._codegen_options_type = CodegenOptions
    return generic_options_from_args(args)


def expand_codegen_arguments(args):
    defaults = CodegenOptions()
    for field in fields(CodegenOptions):
        value = getattr(args, field.name, None)
        if value is None:
            setattr(args, field.name, getattr(defaults, field.name))


CodegenOptions.prepare_args = staticmethod(expand_codegen_arguments)
