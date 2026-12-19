"""Compile an authored PyTorch program with two independent matrix contracts."""

from hashlib import sha256
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_mixed_matrix_capture_runs_with_two_exact_results(tmp_path):
    spec = os.environ.get("MERLIN_OOT_DESIGN")
    runner = os.environ.get("MERLIN_PENGUIN_PERFMODEL")
    if not spec or not runner or not (ROOT / "build/bin/atlas-opt").is_file():
        pytest.skip("set the Atlas spec and Penguin executable and build the native compiler")
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m")
    pytest.importorskip("atlas_mlir_native")
    from m2m.api import convert
    from m2m.bundle import write_manifest, write_program
    from m2m.contract_tile import register_implementation, tile

    from atlas_mlir_native.mxu1_capture import abstract_tile, reference_tile
    from atlas_mlir_native.tile_reference import ordered_fp8_tile
    from merlin.common.digest import sha256_file, write_pretty_json
    from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe
    from merlin.contracts import load_design
    from merlin.oot.grading.probe import compile as compile_oot
    from merlin.oot.repository.hooks import lower
    from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls
    from merlin.testgen.workload.tile_references import tile_result

    design_path = Path(spec).resolve()
    runner = Path(runner).resolve()
    design = load_design(design_path)
    mappings = ("mxu0_matmul", "mxu1_matmul")
    recipes = [reference_recipe(design, mapping) for mapping in mappings]
    first, second = [(design.name, recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
                     for recipe in recipes]
    register_implementation(*first, ordered_fp8_tile, fake=tile_result((32, 32), torch.bfloat16))
    register_implementation(*second, reference_tile, fake=abstract_tile)

    class Products(torch.nn.Module):
        def forward(self, activation, left, right):
            return tile(activation, left, *first), tile(activation, right, *second)

    rng = torch.Generator().manual_seed(202)
    codes = torch.tensor([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], dtype=torch.uint8)
    inputs = tuple(codes[torch.randint(len(codes), (32, 32), generator=rng)].view(torch.float8_e4m3fn)
                   for _ in range(3))
    model = Products().eval()
    exported = torch.export.export(model, inputs)
    result = convert(exported, inputs)
    assert not result.opaque_calls
    expected = model(*inputs)
    bundle = tmp_path / "bundle"
    entry = write_program(bundle / "forward", mlir_text=result.mlir_text, arguments=result.arguments, outputs=expected)
    recipe = {"schema": RECIPE_SET, "contracts": recipes}
    recipe_path = bundle / "recipe.json"
    write_pretty_json(recipe_path, recipe)
    write_manifest(bundle, {"format": "as_authored", "workload": {"name": "mixed_matrix"},
                            "programs": [{"name": "forward", "dir": "forward",
                                          "census": {"integer_contractions": 0}, **entry}],
                            "quantization": {"recipe": {"path": recipe_path.name, "schema": RECIPE_SET,
                                                        "sha256": sha256_file(recipe_path)}}})
    output = tmp_path / "lowered"
    assert lower(ROOT, bundle, [design], output, check_level="final")["ok"]
    source = output / "forward/interface.mlir"
    compiled = tmp_path / "compiled"
    record = compile_oot(ROOT, source, compiled, context=source.with_name("context.json"), design=design_path)
    assert record["mappings"] == list(mappings)
    counts = record["device_image"]["instruction_counts"]
    assert counts["VMATMUL_MXU0"] == counts["VMATMUL_MXU1"] == 1

    linked = tmp_path / "linked.mlir"
    emit_image_call(source, compiled / "compile.json", linked, design=design)
    binder = image_binder(ROOT, design=design, penguin=runner, penguin_sha256=sha256_file(runner))
    invoke = link_image_calls(linked, design=design, bind=binder)
    def serialize(tensor):
        return tensor.contiguous().view(torch.uint8).numpy().tobytes()

    timings = []
    actual = invoke([serialize(value) for value in inputs], timings.append)
    assert actual == tuple(serialize(value) for value in expected)
    assert timings[0]["halt"] == "ecall"
    assert timings[0]["image_sha256"] == sha256((compiled / "program.bin").read_bytes()).hexdigest()
