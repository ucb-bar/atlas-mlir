"""Exercise the placed image with hardware goldens independent of the captured bundle."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

import pytest
import torch
from merlin.compiler.frontend import ir
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.verification.numerical import load_program
from safetensors.torch import load_file

from atlas_mlir.deploy_placed import HALF_LINE_BYTES
from test_hardware_goldens import goldens
from test_mixed_matrix_image import ROOT, check_pair
from tools.check_delay_floors import decode_image
from tools.transfer_calls import written_out


def _compile(source, context, root):
    return compile_oot(ROOT, source, root / "compiled", context=context, design=Path(os.environ["MERLIN_OOT_DESIGN"]))


def exact(*roots):
    """The records of deployments that give the right output, and another one after one byte of the input changed."""
    records = [json.loads((root / "kit/qualification/check.json").read_text()) for root in roots]
    assert all(row["positive"]["result"] == "EXACT" and row["negative"]["result"] == "MISMATCH" for row in records)
    return records


def _transfers(abi, timing):
    """The pieces of half a line that a run moved, and those of the ports. A block may move by shorter transfers."""
    expected = Counter((operation, slot["address"] + offset)
                       for name, operation in (("inputs", "load"), ("outputs", "store")) for slot in abi[name]
                       for offset in range(0, slot["bytes"], HALF_LINE_BYTES))
    assert all(t["bytes"] % HALF_LINE_BYTES == 0 for t in timing["dma"])
    actual = Counter((t["op"], t["addr"] + offset) for t in timing["dma"] for offset in range(0, t["bytes"], HALF_LINE_BYTES))
    rows = {slot["address"] + offset for slot in abi["inputs"] + abi["outputs"] if slot["layout"] == "bf16_row"
            for offset in (0, HALF_LINE_BYTES)}
    assert all(t["bytes"] == HALF_LINE_BYTES for t in timing["dma"] if t["addr"] in rows)
    return actual, expected


def check_frozen_image(design, export, root, case, joined):
    bundle = root / "bundle"
    source = root / "lowered/forward/interface.mlir"
    data = load_program(bundle, "forward", io_only=True)
    args = tuple(a.tobytes() for a in data.arguments)
    manifest, = json.loads((bundle / "bundle.json").read_text())["programs"]
    live, = (r["index"] for r in manifest["arguments"] if r["kind"] == "input")
    seal = json.loads((root / "goldens/seal.json").read_text())
    key = f"case_{case}.output_0"
    expected = load_file(root / "goldens/goldens.safetensors")[key].view(torch.uint8).numpy().tobytes()
    assert sha256(expected).hexdigest() == seal["cases"][case]["outputs"][key]
    graph = torch.export.load(export.graph_path).module()
    hw = goldens.hardware()

    def replay(changed):
        x = torch.frombuffer(bytearray(changed), dtype=torch.bfloat16).reshape(32, 32)
        output = goldens.replay(hw, graph).run(x)
        return (output.contiguous().view(torch.uint8).numpy().tobytes(),)

    record = _compile(source, source.with_name("context.json"), root)
    assert record["connected_image"]["dispatches"] == list(range(len(joined)))
    # With its calls written out, since the two chains share their runs.
    words, _ = written_out([word for word, in struct.iter_unpack("<I", (root / "compiled/program.bin").read_bytes())])
    counts = Counter(name for name, _ in decode_image(design, struct.pack(f"<{len(words)}I", *words)))
    for name in ("VMATMUL_MXU1", "VFP8PACK", "VMUL_BF16", "VADD_BF16", "VRELU"):
        assert counts[name] == 2
    assert counts["VREDMAX_BF16"] == 4
    assert counts["VLI_ALL"] == 2 + len({r["immediate_bits"] for r in joined.values() if r["mapping"] == "scale"})
    assert {k: v["immediate_bits"] for k, v in record["physical_scale_immediates"].items()} == {
        r["function"]: r["immediate_bits"] for r in joined.values() if r["mapping"] == "scale"}
    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    image, signature, _, _ = check_pair(root, source, root / "compiled", design, runner, args, (expected,), replay, 0, live=live)
    slots = {}
    for row, slot, value in zip(manifest["arguments"], image.abi["inputs"], args, strict=True):
        assert row["index"] == slot["index"] and len(value) == slot["bytes"]
        slots[row["name"]] = dict(slot, sha256=sha256(value).hexdigest())
    for occurrence in joined.values():
        occurrence["inputs"] = [slots[name] for name in occurrence["operands"] if name in slots]
        if occurrence["mapping"] == "bias":
            bias, = occurrence["inputs"]
            assert bias["bytes"] == 64 and bias["layout"] == "bf16_row"
    for name in ("invoke", "invoke-flip"):
        actual, expected_dma = _transfers(image.abi, json.loads((root / f"{name}.json").read_text()))
        assert actual == expected_dma
    from tools.check_compiled_tile import validate_image

    with pytest.raises(ValueError, match="layout disagree"):
        bias_slot = next(s for s in image.abi["inputs"] if s["layout"] == "bf16_row")
        bias_slot["bytes"] -= 2
        validate_image(image, signature, design)


def check_shared_parameters(design, root, out):
    """One ABI port per shared parameter, with traffic counted at executed DMA instructions."""
    from reference.ref_numerics import e4m3_vpack
    from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls, load_image

    source = root / "lowered/forward/interface.mlir"
    program = PlacedProgram(source.read_text(), design)
    entry = ir.entry_function(program.module)
    for mapping in ("mxu1_matmul", "bias"):
        left, right = (d.call for d in program.dispatches if d.mapping == mapping)
        right.operands[1] = left.operands[1]
    data = load_program(root / "bundle", "forward", io_only=True)
    args = []
    for arg, tensor in zip(tuple(entry.args), data.arguments, strict=True):
        if arg.uses:
            args.append(tensor.tobytes())
        else:
            entry.body.block.erase_arg(arg)
    entry.update_function_type()
    shared = out / "shared.mlir"
    shared.write_text(ir.print_generic(program.module))
    record = _compile(shared, source.with_name("context.json"), out)
    ports = record["connected_image"]["borrowed_inputs"]
    # Merlin records every borrowed occurrence. The image ABI binds each distinct value once.
    assert sorted(Counter(p["value"] for p in ports).values()) == [1, 2, 2]
    receipt = out / "compiled/compile.json"
    image = load_image(receipt, design)
    linked = out / "linked.mlir"
    emit_image_call(shared, receipt, linked, design=design)
    binder = image_binder(ROOT, design=design, penguin=Path(os.environ["MERLIN_PENGUIN_PERFMODEL"]))
    invoke = link_image_calls(linked, design=design, bind=binder)
    timing = []
    result, = invoke(args, timing.append)
    run, = timing
    (out / "invoke.json").write_text(json.dumps(run, indent=2))
    by_size = {len(data): bytearray(data) for data in args}
    bias = torch.frombuffer(by_size[64], dtype=torch.bfloat16)
    weight = torch.frombuffer(by_size[1024], dtype=torch.uint8).reshape(32, 32)
    value = torch.frombuffer(by_size[2048], dtype=torch.bfloat16).reshape(32, 32)
    hw = goldens.hardware()
    for _ in range(2):
        raw = hw.accumulate(e4m3_vpack(value, -7), weight, "mxu1", compile=False, ipt_variant="numba")
        bits = hw.vadd_trunc(hw.readout(raw, torch.tensor(-18)), bias.view(torch.uint16).int())
        value = bits.short().clamp_min(0).view(torch.bfloat16)
    assert result == value.view(torch.uint8).numpy().tobytes()
    actual, expected = _transfers(image.abi, run)
    assert sorted(slot["bytes"] for slot in image.abi["inputs"]) == [64, 1024, 2048]
    assert actual == expected
