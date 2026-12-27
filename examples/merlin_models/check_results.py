"""Recheck complete model outputs and physical images before indexing an Atlas experiment."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/atlas_mlir/exactness"))
import penguin_model


@lru_cache()
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


@lru_cache()
def image_abi(path):
    return read(path)


@lru_cache()
def executed(path):
    """The words that one launch of an image runs, with its ECALL. No data changes them."""
    run = penguin_model.run_program(path.read_bytes(), interlocked=True)
    verify(run.halted and run.halt == "ecall", f"the run of {path} does not end at an ECALL")
    return run.instructions + 1


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def equal_tensors(actual, expected):
    lhs, rhs = load_file(str(actual)), load_file(str(expected))
    verify(lhs.keys() == rhs.keys(), f"tensor keys differ in {actual}")
    for name, value in lhs.items():
        ref = rhs[name]
        verify(value.shape == ref.shape and value.dtype == ref.dtype
               and value.contiguous().view(torch.uint8).equal(ref.contiguous().view(torch.uint8)),
               f"tensor bits differ for {name} in {actual}")
    return {name: list(value.shape) for name, value in lhs.items()}


def read_plan(source, expected_sha):
    manifest = read(source / "model2mlir/import.json")
    verify(expected_sha == manifest["mlir_sha256"] == digest(source / "model2mlir/model.mlir"),
           f"MLIR hash mismatch in {source}")
    verify(manifest["pt2_sha256"] == digest(source / "model.pt2"), f"source PT2 hash mismatch in {source}")
    return len(manifest["native_calls"])


def mixed_phase(root, plan_path, source, mlir, design_sha, runs):
    """Check the program and every invocation before pointing readers to the executable partition."""
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    verify(plan["schema"] == "atlas.mixed.program.v1" and plan["design_sha256"] == design_sha,
           f"mixed program targets a different contract: {plan_path}")
    verify(plan["source_sha256"] == digest(source) and plan["mlir_sha256"] == digest(mlir),
           f"mixed program source changed: {source}")
    instructions = [(op["key"], op["target"]) for op in plan["instructions"]]
    scheduled = [(key, region["target"]) for region in plan["regions"] for key in region["operations"]]
    verify(instructions == scheduled and len({key for key, _ in scheduled}) == len(scheduled),
           f"mixed partition omits, duplicates or reorders source operations: {plan_path}")
    counts = dict(Counter(r["target"] for r in plan["regions"]))
    verify(runs and set(counts) <= {"host", "device"}, f"missing execution or unknown placement: {plan_path}")
    for recorded_sha, executed, by_target in runs:
        verify((recorded_sha, executed, by_target) == (plan_sha, len(plan["regions"]), counts),
               f"execution and the compiled partition disagree: {plan_path}")
    return {"path": str(plan_path.relative_to(root)), "sha256": plan_sha, "regions": counts, "runs": len(runs)}


def machine(receipt, evidence):
    """Check every image-service reply (tools/run_model_images.py) against the pinned penguin-perfmodel reference."""
    calls = receipt["calls"]
    verify(len(calls) == receipt["contractions"] > 0, "missing physical calls")
    instructions = launches = tile_ops = 0
    images = set()
    revisions = set()
    binaries = set()
    geometry = receipt["tile_abi"]
    # The reference binary must be the clean, pinned, rtl-numerics build in this environment (ATLAS_PENGUIN_ROOT).
    binary = penguin_model.penguin_identity()["binary_sha256"]
    driver = digest(Path(__file__).resolve().parents[2] / "tools/run_model_images.py")
    for call in calls:
        verify(call.get("reference_model") == "penguin-perfmodel", "unrecognized device execution engine")
        revisions.add(call["reference_model_revision"])
        binaries.add(call["reference_model_binary_sha256"])
        verify(call["reference_model"] == call["backend"] == "penguin-perfmodel" and call["numerics"] == "rtl"
               and call["reference_model_revision"] == penguin_model.PENGUIN_PIN,
               "unrecognized device execution engine")
        verify(call["reference_model_binary_sha256"] == binary and call["model_driver_sha256"] == driver,
               "physical runner or reference model binary differs from the saved execution")
        tile_ops += call["k32_instructions"]
        m, k, n = call["mkn"]
        tm, tk, tn = ((length + geometry[key] - 1) // geometry[key] for length, key in
                      ((m, "tile_m"), (k, "tile_k"), (n, "tile_n")))
        panels = 0
        for segment, (directory, program) in enumerate(zip(call["image_directories"], call["programs"], strict=True)):
            path = Path(directory) / "program.bin"
            image_hash = digest(path)
            abi_path = path.with_name("abi.json")
            verify(digest(abi_path) == program["abi_sha256"], f"physical ABI changed in {directory}")
            abi = image_abi(abi_path)
            ports = abi["inputs"]
            seed = int(segment > 0)
            count = (len(ports) - seed) // 2
            verify(abi["geometry"] == geometry and count > 0 and 2 * count + seed == len(ports) <= geometry["input_slots"]
                   and len(abi["outputs"]) == 1 <= geometry["output_slots"]
                   and [p["dtype"] for p in ports] == ["fp8_e4m3fn"] * (2 * count) + ["bf16"] * seed
                   and abi["outputs"][0]["dtype"] == "bf16" and program["launches"] == tm * tn,
                   f"matmul extents, continuation ports or tile ABI disagree in {directory}")
            panels += count
            verify(image_hash == program["program_sha256"] and program["words"] * 4 == path.stat().st_size,
                   f"physical image hash or size mismatch in {directory}")
            verify(program["instructions_executed"] == executed(path) * program["launches"] > 0,
                   f"physical instruction count disagrees with issued image in {directory}")
            images.add(image_hash)
            instructions += program["instructions_executed"]
            launches += program["launches"]
        verify(panels == tk and call["k32_instructions"] == tm * tn * tk, "incomplete physical tile coverage")
    verify(len(revisions) == len(binaries) == 1, "mixed reference model revisions or binaries")
    return {"contractions": len(calls), "k32_instructions": tile_ops, "image_launches": launches,
            "physical_instructions": instructions, "image_sha256": sorted(images),
            "reference_model": "penguin-perfmodel", "reference_model_revision": revisions.pop(),
            "reference_model_binary_sha256": binaries.pop(), "numerics": "rtl", "tile_abi": geometry}


def tiny_llama(root):
    run = read(root / "execution/run.json")
    verify(run["status"] == "passed", "TinyLlama execution failed")
    outputs, plans = {}, {}
    for name in ("prefill", "decode"):
        phase = run["phases"][name]
        outputs[name] = equal_tensors(root / f"execution/{name}.safetensors", root / f"reference/{name}.safetensors")
        count = read_plan(root / name, phase["model2mlir_sha256"])
        plans[name] = mixed_phase(root.parent, root / "execution/mixed" / name / "program.json",
                                  root / name / "model.pt2", root / name / "model2mlir/model.mlir",
                                  run["executor"]["design_sha256"],
                                  [(phase["mixed_program_sha256"], phase["regions_executed"], phase["region_counts"])])
        verify(count == phase["verified_mlir_operations"] and phase["layers"] == 22,
               f"incomplete TinyLlama {name}")
        verify(phase["checks"]["logits"]["words"] == 32000 and phase["checks"]["cache"]["bf16_words_differ"] == 0,
               f"incomplete TinyLlama output comparison at {name}")
    return {"receipt": "tiny_llama/execution/run.json", "outputs": outputs, "programs": plans,
            "machine": machine(run["executor"], root.parent)}


def resnet(root):
    directory = root / "mlir_program"
    check = read(directory / "check.json")
    for filename, key in (("program.mlir", "program_sha256"), ("execution.json", "execution_sha256"),
                          ("program.json", "program_receipt_sha256")):
        verify(digest(directory / filename) == check[key], f"ResNet source or image changed: {filename}")
    actual = np.load(directory / "logits.npy", allow_pickle=False)
    expected = np.load(root / "reference/logits.npy", allow_pickle=False)
    verify(actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes(),
           "ResNet logits differ")
    verify(actual.size == check["logits_exact"] == 1000 and check["physical_contractions_exact"] == 54,
           "incomplete ResNet classifier")
    metadata = read(directory / "program.json")
    execution = read(directory / "execution.json")
    verify(metadata["bundle_sha256"] == digest(root / "model2mlir/bundle.json"),
           "ResNet input bundle differs from compiled source")
    program, = read(root / "model2mlir/bundle.json")["programs"]
    run = (metadata["mixed_program_sha256"], metadata["mixed_regions_executed"], metadata["mixed_region_counts"])
    artifact = mixed_phase(root.parent, directory / "mixed/program.json", root / "model2mlir" / program["dir"] / "model.mlir",
                           directory / "mixed/program.mlir", execution["design_sha256"], [run])
    return {"receipt": "resnet50_v1_5/mlir_program/check.json", "outputs": {"logits": list(actual.shape)},
            "programs": {"forward": artifact}, "machine": machine(execution, root.parent)}


def smolvla(root):
    directory = root / "compiled_phases"
    run = read(directory / "result.json")
    verify(run["status"] == "passed" and len(run["steps"]) == 10, "incomplete SmolVLA flow")
    for phase in ("prefix", "denoise"):
        count = read_plan(root / "graphs" / phase, run["source_phase_mlir_sha256"][phase])
        rows = [run["prefix"]] if phase == "prefix" else run["steps"]
        verify(all(row["verified_mlir_operations"] == count for row in rows), f"incomplete SmolVLA {phase}")
    verify(digest(root / "graphs/action_decode/model.mlir") == run["source_phase_mlir_sha256"]["action_decode"],
           "SmolVLA action decoder changed")
    plans = {}
    for name, invocations in (("prefix", [run["prefix"]]), ("denoise", run["steps"]),
                              ("action_decode", [run["action_decode"]])):
        source = root / "graphs" / name
        mlir = source / ("model.mlir" if name == "action_decode" else "model2mlir/model.mlir")
        plans[name] = mixed_phase(root.parent, directory / "mixed" / name / "program.json", source / "model.pt2",
                                  mlir, run["execution"]["design_sha256"],
                                  [(r["program_sha256"], r["regions_executed"], r["region_counts"]) for r in invocations])
    comparison = read(root / "comparison.json")
    compiled = comparison["compiled_phases"]
    verify(compiled["result_sha256"] == digest(directory / "result.json") and
           compiled["physical_products_with_matching_operands_and_readbacks"] == run["execution"]["contractions"],
           "SmolVLA compiled physical operands or readbacks lack independent checks")
    outputs = equal_tensors(directory / "actions.safetensors", root / "reference/actions.safetensors")
    with (root / "device/dispatch.jsonl").open() as device, (root / "reference/dispatch.jsonl").open() as oracle:
        rows = 0
        for a, b in zip(device, oracle, strict=True):
            actual, reference = json.loads(a), json.loads(b)
            verify(all(actual[key] == reference[key] for key in ("phase", "call", "role", "site", "result_sha256")),
                   f"SmolVLA independent result differs at {actual['site']}")
            rows += 1
    verify(rows == comparison["reference_hw"]["full_tensor_outputs_checked"] > 0 and outputs["dataset_actions"] == [1, 50, 14], "missing SmolVLA actions or comparisons")
    return {"receipt": "smolvla/compiled_phases/result.json", "outputs": outputs, "independent_results": rows, "programs": plans,
            "machine": machine(run["execution"], root.parent)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    result = {"schema": "atlas.oot.whole-model-evidence.v1", "models": {
        "tiny_llama": tiny_llama(args.results / "tiny_llama"),
        "resnet50_v1_5": resnet(args.results / "resnet50_v1_5"),
        "smolvla": smolvla(args.results / "smolvla")}}
    for item in result["models"].values():
        item["receipt_sha256"] = digest(args.results / item["receipt"])
    (args.results / "index.json").write_text(json.dumps(result, indent=2) + "\n")
