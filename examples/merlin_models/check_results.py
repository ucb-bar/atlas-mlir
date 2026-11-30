"""Recheck complete model outputs and physical images before indexing an Atlas experiment."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


@lru_cache()
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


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


def machine(receipt, evidence):
    calls = receipt["calls"]
    verify(len(calls) == receipt["contractions"] > 0, "missing physical calls")
    instructions = launches = tile_ops = 0
    images = set()
    revisions = set()
    qualifications = set()
    qualification = digest(evidence / "qualification.json")
    oot = Path(__file__).resolve().parents[2]
    driver = digest(oot / "tools/run_model_images.py")
    batched_dot = digest(oot / "python/atlas_mlir/exactness/batched_dot.c")
    qualified_dot = digest(oot / "python/atlas_mlir/exactness/qualified_native_dot.c")
    for call in calls:
        revisions.add(call["npu_model"])
        qualifications.add(call["qualification_sha256"])
        verify(call["backend"] == "functional" and call["numerics"] == "qualified_native_model47",
               "unrecognized device execution engine")
        verify(call["qualification_sha256"] == qualification and call["model_driver_sha256"] == driver
               and call["batched_adapter_sha256"] == batched_dot and call["dot_build"]["c_source_sha256"] == qualified_dot,
               "physical runner or arithmetic qualification differs from the saved execution")
        tile_ops += call["k32_instructions"]
        for directory, program in zip(call["image_directories"], call["programs"], strict=True):
            path = Path(directory) / "program.bin"
            image_hash = digest(path)
            verify(digest(path.with_name("abi.json")) == program["abi_sha256"], f"physical ABI changed in {directory}")
            verify(image_hash == program["program_sha256"] and program["words"] * 4 == path.stat().st_size,
                   f"physical image hash or size mismatch in {directory}")
            verify(program["instructions_executed"] == program["words"] * program["launches"] > 0,
                   f"physical instruction count disagrees with issued image in {directory}")
            images.add(image_hash)
            instructions += program["instructions_executed"]
            launches += program["launches"]
    verify(len(revisions) == len(qualifications) == 1, "mixed simulator revisions or numeric qualifications")
    return {"contractions": len(calls), "k32_instructions": tile_ops, "image_launches": launches,
            "physical_instructions": instructions, "image_sha256": sorted(images),
            "npu_model": revisions.pop(), "qualification_sha256": qualifications.pop()}


def tiny_llama(root):
    run = read(root / "execution/run.json")
    verify(run["status"] == "passed", "TinyLlama execution failed")
    outputs = {}
    for name in ("prefill", "decode"):
        phase = run["phases"][name]
        outputs[name] = equal_tensors(root / f"execution/{name}.safetensors", root / f"reference/{name}.safetensors")
        count = read_plan(root / name, phase["model2mlir_sha256"])
        verify(count == phase["verified_mlir_operations"] and phase["layers"] == 22,
               f"incomplete TinyLlama {name}")
        verify(phase["checks"]["logits"]["words"] == 32000 and phase["checks"]["cache"]["bf16_words_differ"] == 0,
               f"incomplete TinyLlama output comparison at {name}")
    return {"receipt": "tiny_llama/execution/run.json", "outputs": outputs, "machine": machine(run["executor"], root.parent)}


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
    verify(read(directory / "program.json")["bundle_sha256"] == digest(root / "model2mlir/bundle.json"),
           "ResNet input bundle differs from compiled source")
    return {"receipt": "resnet50_v1_5/mlir_program/check.json", "outputs": {"logits": list(actual.shape)},
            "machine": machine(read(directory / "execution.json"), root.parent)}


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
    return {"receipt": "smolvla/compiled_phases/result.json", "outputs": outputs, "independent_results": rows,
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
