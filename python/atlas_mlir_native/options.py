"""Atlas-owned code generation choices."""

from dataclasses import asdict, dataclass, field, fields
from .soc import SOC
from merlin.compiler.semantic.codegen import (
    IO_MEMORY_OPTIONS, CodegenOptions as GenericCodegenOptions, codegen_options, materialization_cache,
    choose_reduction_unroll, current_codegen_options as generic_current_options,
    options_from_args as generic_options_from_args,
)

NATIVE_PIPELINES = ("mandatory", "optimized")
STAGING_STORAGE = ("dram", "vmem", "vmem-inputs")
LOOPED_OPERAND_REUSE = ("ordered", "resident-a")
# Operand launches of ordered K steps: four tile pairs per group (the baseline), or each pair launched when the pair four
# steps earlier is consumed. Only the deploy's complete-plan selection (atlas_mlir.plan_selection) selects "rolled".
ORDERED_K_LAUNCH = ("grouped", "rolled")
QUANTIZED_OPERAND_REUSE = (
    "ordered", "row-cache", "prefix-cache", "wide-cache", "paired-cache", "panel-cache",
)


@dataclass(frozen=True)
class CodegenOptions(GenericCodegenOptions):
    application_deployment: str | None = None
    native_pipeline: str = "mandatory"
    # Temporary: adjacent_patterns and the nine Boolean fields below have no command-line switch, and deploy never
    # selects them. Replacement: the optimized-pipeline follow-up pull request registers their switches.
    adjacent_patterns: str = ""
    exponent_page_cache: bool = False
    staging_storage: str = "dram"
    looped_operand_reuse: str = "ordered"
    quantized_operand_reuse: str = "ordered"
    exact_binary_lane_groups: bool = False
    exact_binary_vector_preflight: bool = False
    exact_cast_vector_preflight: bool = False
    static_quantizer_sizing: bool = False
    exact_binary_routes: bool = False
    capture_postspill: bool = False
    kernel_library: bool = False
    device_kv_quantizer: bool = False
    ordered_k_launch: str = "grouped"

    def __post_init__(self):
        super().__post_init__()
        if self.application_deployment not in (None, "onchip"):
            raise ValueError("application deployment must be onchip or unset")
        for name, choices in (
            ("native_pipeline", NATIVE_PIPELINES),
            ("staging_storage", STAGING_STORAGE),
            ("looped_operand_reuse", LOOPED_OPERAND_REUSE),
            ("quantized_operand_reuse", QUANTIZED_OPERAND_REUSE),
            ("ordered_k_launch", ORDERED_K_LAUNCH),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {', '.join(choices)}")
        if type(self.adjacent_patterns) is not str:
            raise ValueError("adjacent_patterns must be a string")
        for name in (
            "exponent_page_cache", "exact_binary_lane_groups", "exact_binary_vector_preflight",
            "exact_cast_vector_preflight", "static_quantizer_sizing", "exact_binary_routes",
            "capture_postspill", "kernel_library",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be Boolean")
        if type(self.device_kv_quantizer) is not bool:
            raise ValueError("device_kv_quantizer must be Boolean")

    def identity_record(self):
        record = super().identity_record()
        if self.application_deployment is None:
            del record["application_deployment"]
        for name in (
            "native_pipeline", "adjacent_patterns", "exponent_page_cache", "staging_storage",
            "looped_operand_reuse", "quantized_operand_reuse", "exact_binary_lane_groups",
            "exact_binary_vector_preflight", "exact_cast_vector_preflight", "static_quantizer_sizing",
            "exact_binary_routes", "capture_postspill", "kernel_library",
        ):
            if getattr(self, name) == getattr(type(self), name):
                del record[name]
        if self.ordered_k_launch == "grouped":
            del record["ordered_k_launch"]
        if not self.device_kv_quantizer:
            del record["device_kv_quantizer"]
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


def configure_codegen_parser(parser):
    """Register Atlas-only switches after Merlin's target-neutral arguments."""

    parser.add_argument("--application-cost-candidate", help="reproduce one complete-plan costing candidate")
    parser.add_argument("--application-deployment", choices=("onchip",), default=None,
                        help="publish fixed deployment bindings for the Atlas on-chip memory map")
    for name, choices in (
        ("native_pipeline", NATIVE_PIPELINES), ("staging_storage", STAGING_STORAGE),
        ("looped_operand_reuse", LOOPED_OPERAND_REUSE),
        ("quantized_operand_reuse", QUANTIZED_OPERAND_REUSE),
    ):
        parser.add_argument("--" + name.replace("_", "-"), choices=choices, default=None)

    # Unset switches take their CodegenOptions defaults in expand_codegen_arguments.
    for action in parser._actions:
        if action.dest == "application_residency":
            action.default = None
    parser.add_argument("--no-application-residency", dest="application_residency", action="store_false", default=None)
    parser.set_defaults(_codegen_options_type=CodegenOptions)


def expand_codegen_arguments(args):
    if not hasattr(args, "_explicit_codegen_fields"):
        args._explicit_codegen_fields = frozenset(field.name for field in fields(CodegenOptions)
            if getattr(args, field.name, None) is not None)
    recipe = getattr(args, "recipe", None)
    if recipe is not None:
        raise ValueError(f"unknown Atlas recipe: {recipe}; Atlas declares no recipe, and deploy uses the mandatory pipeline")
    selected = {}
    identity = getattr(args, "application_cost_candidate", None)
    if identity is not None:
        if not getattr(args, "application", False):
            raise ValueError("a cost candidate requires application compilation or application replay")
        selected = candidate_codegen_options(identity)
        for name, value in selected.items():
            if name in args._explicit_codegen_fields and getattr(args, name) != value:
                raise ValueError(f"candidate conflicts with explicit {name}")
    defaults = CodegenOptions()
    for field in fields(CodegenOptions):
        value = getattr(args, field.name, None)
        if value is None:
            # A cost candidate's options apply where no switch set the field (a conflicting switch refused above).
            setattr(args, field.name, selected.get(field.name, getattr(defaults, field.name)))


CodegenOptions.prepare_args = staticmethod(expand_codegen_arguments)


def candidate_codegen_options(identity):
    """The grouped baseline and its sole complete-plan alternative."""
    if identity == "original.single.original":
        return {}
    if identity == "original.single.original+rolled-k-launch":
        return {"ordered_k_launch": "rolled"}
    raise ValueError(f"unknown application cost candidate {identity!r}")
