"""The virtual-to-image back half shared by every Atlas device program.

tools/compile.py lowers a Merlin tile to virtual Atlas IR and calls
`virtual_to_image`; the VPU emitter does the same from its own virtual IR.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import struct
import subprocess

from merlin.contracts import isa
from merlin.contracts.forbidden import forbidden


def load_policy(root):
    """The OOT repository policy at `root`, refused when it has problems."""
    from merlin.oot.repository import hooks, manifest

    policy = hooks.load(root, manifest.load(root))
    if policy.problems:
        raise ValueError(str(policy.problems))
    return policy


def image_passes(policy):
    """The target passes after the tile level, then the tile conversion with the passes after the ISA level."""
    conversion = next(step.pass_name for step in policy.manifest.conversions if step.source == "tile")
    return ([p.name for p in policy.passes if p.after == "tile"],
            [conversion, *(p.name for p in policy.passes if p.after == "isa")])


def checked_image(design, words, products, *, mapping=None, residency=()):
    modes = design.isa["instructions"]
    disallowed = forbidden(design)
    counts = Counter()
    image = bytearray()
    mxu0_weights, mxu0_products = {}, []
    stages = design.software["mappings"][mapping]["stages"] if mapping else ()
    roles = {stage["instruction"]: stage["role"] for stage in stages}
    retained = {row["consumer"]: row["producer"] for row in residency if row["kind"] == "retain_rounded_partial"}
    accumulators = {}
    product = 0
    for pc, encoded in enumerate(words):
        word = int(encoded, 16)
        name, operands = isa.decode(modes, word)
        if name in disallowed:
            raise ValueError(disallowed[name].why())
        if isa.encode(modes, name, operands) != word:
            raise ValueError(f"native word {word:08x} differs from the declared encoding of {name}")
        if mapping and name.endswith(("_MXU0", "_MXU1")):
            if name not in roles:
                raise ValueError(f"word {pc}: {name} is outside the selected {mapping} stages")
            role = roles[name]
            slot = operands.get("accumulator")
            if role == "load_seed":
                if slot in accumulators:
                    raise ValueError(f"word {pc}: seed overwrites a live accumulator")
                accumulators[slot] = "seed"
            elif role in ("first_product", "next_product"):
                expected = retained.get(product, "seed") if role == "next_product" else None
                if accumulators.get(slot) != expected:
                    raise ValueError(f"word {pc}: product {product} has the wrong accumulator source")
                accumulators[slot] = product
                product += 1
            elif role == "readout" and accumulators.pop(slot, None) in (None, "seed"):
                raise ValueError(f"word {pc}: readout has no product in its accumulator")
        if mapping == "mxu0_matmul":
            if name == "VMATPUSH_W_MXU0":
                mxu0_weights[operands["weight_slot"]] = pc
            elif name in ("VMATMUL_MXU0", "VMATMUL_ACC_MXU0"):
                slot = operands["weight_slot"]
                if slot not in mxu0_weights:
                    raise ValueError(f"word {pc}: MXU0 product has no established physical weight slot")
                mxu0_products.append((pc, slot, mxu0_weights[slot]))
        counts[name] += 1
        image.extend(struct.pack("<I", word))
    if accumulators:
        raise ValueError("image leaves a seed or product in a live accumulator")
    for name, required in products.items():
        if counts[name] != required:
            raise ValueError(f"placed graph requires {required} occurrences of {name}, emitted {counts[name]}")
    acknowledged = []
    if mapping == "mxu0_matmul":
        selected = {row["consumer"]: row for row in residency}
        previous_pushes = set()
        for index, (pc, slot, push) in enumerate(mxu0_products):
            request = selected.get(index)
            if request is None:
                if push in previous_pushes:
                    raise ValueError(f"word {pc}: physical image retains an unselected MXU0 weight")
            else:
                producer_pc, producer_slot, producer_push = mxu0_products[request["producer"]]
                if (slot, push) != (producer_slot, producer_push):
                    raise ValueError(f"word {pc}: selected residency {request['id']} lost its original physical weight")
                acknowledged.append({**request, "unit": 0, "weight_slot": slot, "push_word": push,
                                     "producer_word": producer_pc, "consumer_word": pc})
            previous_pushes.add(push)
    else:
        acknowledged = [row for row in residency if row["kind"] == "retain_rounded_partial"]
    return image, dict(sorted(counts.items())), acknowledged


def virtual_to_image(work, lower, emit, design, policy, products, geometry, check_binary, check_delays, *,
                     mapping=None, residency=()):
    """Lower `work/virtual.mlir` to a checked image in `work/program.bin`.

    `lower(src, dest, names)` runs atlas-opt in `work`, `policy` is the OOT
    repository policy whose target passes and tile conversion run,
    `check_binary` is the DMA ring check, and `check_delays` is the delay floor
    check. Returns the image, its words, its instruction counts, and the
    residency the image acknowledges.
    """
    tile_passes, machine_passes = image_passes(policy)
    lower("virtual.mlir", "optimized.mlir", tile_passes)
    lower("optimized.mlir", "machine.mlir", machine_passes)
    lower("machine.mlir", "llvm.mlir", ["convert-atlas-to-llvm"])
    words = subprocess.check_output([emit, "machine.mlir"], cwd=work, text=True).splitlines()
    image, counts, acknowledged = checked_image(design, words, products, mapping=mapping, residency=residency)
    if not image:
        raise ValueError("native emitter returned no instructions")
    if len(image) > geometry.imem_bytes:
        raise ValueError("emitted image exceeds selected instruction memory capacity")
    dma = check_binary(image)
    if dma["status"] != "PASS":
        raise ValueError(f"DMA ring order check failed at word {dma['word']}: {dma['reason']}")
    late = check_delays(design, image)
    if late:
        raise ValueError(f"delay floor check failed: {late[0]}")
    (work / "program.bin").write_bytes(image)
    return image, words, counts, acknowledged


def prove_instruction_budget(work, binaries):
    """Verify the lowered schedule and prove its worst-case launch length."""
    from .limits import functional_instruction_limit
    from .restoration_budget import instruction_bound

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    subprocess.run([opt, "--verify-atlas-generated-schedule", "--verify-atlas-machine-stream",
                    "--verify-atlas-timing", "machine.mlir", "-o", "/dev/null"], cwd=work, check=True)
    program = json.loads(subprocess.check_output([emit, "--program-json", "machine.mlir"], cwd=work, text=True))
    limit = functional_instruction_limit()
    bound = instruction_bound((work / "virtual.mlir").read_text(), (work / "machine.mlir").read_text(),
                              program, max_instructions=limit)
    # Resident dispatch can enter the image through a JAL and its delay slot.
    bound["launch_instruction_bound"] = bound["instruction_bound"] + 2
    bound["admitted"] &= bound["launch_instruction_bound"] <= limit
    (work / "instruction_bound.json").write_text(json.dumps(bound, indent=2) + "\n")
    if not bound["admitted"]:
        raise ValueError("Atlas image exceeds its functional instruction budget")
