"""Reconcile full-model source regions, physical instruction receipts and the independent exact replay."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch

from merlin.compiler.frontend.ir import float_contraction, parse
from m2m.bundle import validate_bundle
from run_smolvla import digest, tensor_digest, write
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_results import executed


def read(path):
    return json.loads(path.read_text())


def load_run(path):
    result = read(path / "result.json")
    for k, file in (("setup_sha256", "setup.json"), ("artifact_sha256", "actions.safetensors"),
                    ("dispatch_sha256", "dispatch.jsonl"), ("steps_sha256", "steps.json")):
        if result[k] != digest(path / file):
            raise ValueError(f"{file} differs from the {path.name} receipt")
    rows = [json.loads(s) for s in (path / "dispatch.jsonl").read_text().splitlines()]
    return result, rows


def source_regions(path):
    module = parse(path.read_text())
    module.verify()
    regions = []
    for op in module.walk():
        if float_contraction(op):
            attributes = op.attributes
            owner = attributes.get("prov.fqn")
            regions.append({"owner": owner.data if owner else None, "region": attributes["prov.region_id"].data,
                            "aten": attributes["prov.aten"].data, "operands": [list(v.type.get_shape())
                            for v in op.operands[:2]]})
    return regions


def check_region(row, source):
    lhs, rhs = row["lhs_shape"], row["rhs_shape"]
    norm = math.prod(lhs[:-1])
    m, k, n = lhs[-2], lhs[-1], rhs[-2]
    if row["role"] == "RefQuantConv2d":
        shapes = [[n, k], [k, norm]]
        ops = ["aten.convolution.default"]
    elif row["role"] == "RefQuantLinear":
        shapes = [[norm, k], [k, n]]
        ops = ["aten.mm.default", "aten.addmm.default"]
    else:
        if row["role"] not in {"qk", "av"} or lhs[:-2] != rhs[:-2]:
            raise ValueError(f"unknown runtime role or inconsistent head counts at {row['site']}")
        shapes = [[math.prod(lhs[:-2]), m, k], [math.prod(rhs[:-2]), k, n]]
        ops = ["aten.bmm.default"]
    if source["operands"] != shapes or source["aten"] not in ops:
        raise ValueError(f"model2MLIR region differs from live operands at {row['phase']}/{row['call']}: {source}")
    if source["owner"] is None and source["aten"] != "aten.bmm.default":
        raise ValueError(f"unexpected anonymous source site {source}")
    if source["owner"] is not None and source["owner"] != row["site"]:
        raise ValueError(f"runtime and source owners disagree at {source['region']}")


def physical_codes(call):
    return call["mkn"], call["operand_sha256"], call["output_sha256"]


def bind_compiled(base, phases, physical, expected_actions, receipt):
    compiled = read(receipt)
    if compiled["status"] != "passed" or compiled["output"]["dataset_actions_sha256"] != expected_actions:
        raise ValueError("compiled phase trajectory disagrees with the original policy")
    for phase, digest_value in compiled["source_phase_mlir_sha256"].items():
        directory = base / "graphs" / phase
        path = directory / "model.mlir" if phase == "action_decode" else directory / "model2mlir/model.mlir"
        if digest(path) != digest_value:
            raise ValueError(f"compiled {phase} model2MLIR graph differs from its receipt")
    live = compiled["execution"]["calls"]
    index = 0
    removed = []
    for phase, grid in phases.items():
        sites = compiled["prefix"]["device"] if phase == "prefix" else compiled["steps"][int(phase.split("-")[1])]["device"]
        cursor = 0
        for node in sites:
            count = math.prod(node["rhs_physical"][:-2])
            actual = live[index:index + count]
            while cursor < len(grid):
                region = grid[cursor]
                first = region["physical_start"]
                group = physical[first:first + region["physical_count"]]
                cursor += 1
                if list(map(physical_codes, group)) == list(map(physical_codes, actual)):
                    region.update({"compiled_node": node["node"], "compiled_physical_start": index})
                    break
                if phase != "prefix":
                    raise ValueError(f"compiled/source operand or readback mismatch at {phase}/{region['index']}")
                removed.append(region["source_region"])
            else:
                raise ValueError(f"no matching complete device contraction for {phase}/{node['node']}")
            index += count
        trailing = grid[cursor:]
        if phase != "prefix" and trailing:
            raise ValueError(f"compiled denoiser omitted {len(trailing)} eager products")
        removed.extend(region["source_region"] for region in trailing)
    if index != len(live):
        raise ValueError("compiled plan contains unmatched physical calls")
    return {"logical_products": len(compiled["prefix"]["device"]) + sum(len(t["device"]) for t in compiled["steps"]),
            "physical_products_with_matching_operands_and_readbacks": index,
            "source_prefix_regions_unused_by_kv_boundary": removed,
            "result_sha256": digest(receipt)}


def verify(args):
    validate_bundle(args.bundle)
    base = args.runs
    native, rows = load_run(base / "device")
    device = read(base / "device/setup.json")
    if native["mode"] != "device" or device["mode"] != "device":
        raise ValueError("expected an instruction-model execution")
    delivered = load_file(str(base / "device/actions.safetensors"))
    proven = read(args.input_provenance)
    info = next(f for f in proven["provenance"]["dataset"]["source_files"] if f["path"] == "meta/stats.json")
    if digest(args.stats) != info["sha256"] or proven["output_sha256"] != device["observation_sha256"]:
        raise ValueError("dataset action statistics or observation differ from the run")
    stats = read(args.stats)["action"]
    normalized = delivered["policy_actions"]
    width = len(stats["mean"])
    expected = delivered["flow"][:, :, :width]
    torch.testing.assert_close(normalized, expected, rtol=0, atol=0)
    expected = normalized * torch.tensor(stats["std"]) + torch.tensor(stats["mean"])
    torch.testing.assert_close(expected, delivered["dataset_actions"], rtol=0, atol=0)
    if tensor_digest(expected) != native["dataset_actions_sha256"]:
        raise ValueError("physical action tensor differs from recorded digest")
    manifest = read(args.bundle / "bundle.json")
    b = manifest["workload"]["params"]
    if b["checkpoint"]["revision"] != Path(device["checkpoint"]).name:
        raise ValueError("model2MLIR checkpoint does not match native execution")
    stages = {}
    for program in manifest["programs"]:
        mlir = args.bundle / program["dir"] / "model.mlir"
        stages[program["name"]] = {"mlir_sha256": digest(mlir), "regions": source_regions(mlir)}
    physical = native["execution"]["calls"]
    pos = lanes = launches = retired = 0
    seen = set()
    phases = defaultdict(list)
    for row in rows:
        phase = row["phase"]
        idx = len(phases[phase])
        source = stages["prefix_encode" if phase == "prefix" else "flow_denoise"]["regions"][idx]
        check_region(row, source)
        if row["call"] != idx or row["full_k_reference_samples"] != 1:
            raise ValueError(f"unchecked or reordered {phase} dispatch {idx}")
        seen.add((row["site"], row["role"]))
        lhs, rhs = row["lhs_shape"], row["rhs_shape"]
        batch = math.prod(rhs[:-2])
        m = math.prod(lhs[:-1]) if len(rhs) == 2 else lhs[-2]
        rk, lk, n = rhs[-1], lhs[-1], rhs[-2]
        for call in physical[pos:pos + batch]:
            if rk != lk or call["mkn"] != [m, lk, n]:
                raise ValueError(f"physical contraction differs at {phase}/{idx}")
            if call["k32_instructions"] != math.ceil(m/32)*math.ceil(lk/32)*math.ceil(n/32):
                raise ValueError(f"physical tile count differs at {phase}/{idx}")
            lanes += call["k32_instructions"]
            for directory, image in zip(call["image_directories"], call["programs"], strict=True):
                launches += image["launches"]
                retired += image["instructions_executed"]
                program = Path(directory) / "program.bin"
                if (digest(program) != image["program_sha256"]
                        or image["instructions_executed"] != executed(program) * image["launches"]):
                    raise ValueError("incomplete physical model program")
        phases[phase].append({"index": idx, "source_region": source["region"], "site": row["site"],
                              "role": row["role"], "physical_start": pos, "physical_count": batch})
        pos += batch
    if pos != len(physical) or len(phases) != device["expected_denoise_steps"] + 1:
        raise ValueError("physical dispatch count or phase count differs")
    for phase, seen_calls in phases.items():
        if len(seen_calls) != len(stages["prefix_encode" if phase == "prefix" else "flow_denoise"]["regions"]):
            raise ValueError(f"incomplete source phase {phase}")
    if stages["action_decode"]["regions"]:
        raise ValueError("unexpected contraction in action_decode")
    report = {"model2mlir_bundle_sha256": digest(args.bundle / "bundle.json"), "stages": stages, "phases": phases,
              "device": {"logical_products": len(rows), "physical_products": pos, "k32_instructions": lanes,
                         "instruction_executions": retired, "image_launches": launches,
                         "unused_owners": sorted(set(map(tuple, device["owners"])) - seen)},
              "physical_actions": {"shape": list(expected.shape), "stats_sha256": digest(args.stats),
                                   "sha256": tensor_digest(expected)}, "source_binding": "all product regions checked in order"}
    receipt = args.compiled or base / "compiled_phases/result.json"
    if args.compiled or receipt.is_file():
        report["compiled_phases"] = bind_compiled(base, phases, physical, native["dataset_actions_sha256"], receipt)
    if args.reference:
        reference, oracle = load_run(args.reference)
        reference_setup = read(args.reference / "setup.json")
        if reference["mode"] != "reference" or reference_setup["mode"] != "reference" or any(
                row["full_k_reference_samples"] != 0 for row in oracle):
            raise ValueError("expected an independent full source arithmetic replay")
        for key in ("model_sha256", "config_sha256", "observation_sha256", "exporter_revision"):
            if reference_setup[key] != device[key]:
                raise ValueError(f"independent reference differs in {key}")
        if reference_setup["profile"]["weight_codes_sha256"] != device["profile"]["weight_codes_sha256"]:
            raise ValueError("independent reference used different quantized model weights")
        expected_calls = [{k:v for k, v in r.items() if k != "full_k_reference_samples"} for r in oracle]
        actual_calls = [{k:v for k, v in r.items() if k != "full_k_reference_samples"} for r in rows]
        if expected_calls != actual_calls or reference["steps_sha256"] != native["steps_sha256"]:
            raise ValueError("per-operator full-tensor output or denoising trajectory differs from reference_hw")
        independent = load_file(str(args.reference / "actions.safetensors"))
        for key in delivered:
            if not torch.equal(delivered[key].view(torch.int32), independent[key].view(torch.int32)):
                raise ValueError(f"{key} differs from independent reference")
        report["reference_hw"] = {"full_tensor_outputs_checked": len(rows),
                                  "actions_words_checked": normalized.numel(),
                                  "reference_sha256": digest(args.reference / "result.json")}
    if (base / "bf16/result.json").is_file():
        clean, _ = load_run(base / "bf16")
        other = load_file(str(base / "bf16/actions.safetensors"))["dataset_actions"]
        delta = delivered["dataset_actions"].double() - other.double()
        differing = int(torch.count_nonzero(delta).item())
        report["clean_bf16"] = {"output_sha256": clean["dataset_actions_sha256"],
                                "coordinates": delta.numel(), "different_coordinates": differing,
                                "bit_exact_with_clean_bf16": bool(torch.equal(
                                    delivered["dataset_actions"].view(torch.int32), other.view(torch.int32))),
                                "physical_action_rmse": float(delta.square().mean().sqrt()),
                                "physical_action_max_abs": float(delta.abs().max())}
    write(args.out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("bundle", "runs", "stats", "input-provenance", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--compiled", type=Path, help="mixed program execution result.json to audit")
    parser.add_argument("--reference", type=Path)
    verify(parser.parse_args())
