"""Execute the complete native FP8 source graphs with live prefix KV, flow state and action decode."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from atlas_mlir_native.native_fx import AtlasPhase, load_phase, load_plan
from atlas_mlir_native.model_executor import ModelExecutor
from m2m.bundle import validate_bundle
from m2m.export import prepare_program
from run_smolvla import digest, exporter, tensor_digest, write


def read_program(directory, bundle_hash, policy_hash):
    model, fixture = load_phase(directory, bundle_hash, policy_hash)
    plan, plan_digest = load_plan(directory)
    return prepare_program(model, fixture).module(), plan, fixture, plan_digest


def checked_run(module, planned, executor, args):
    runner = AtlasPhase(module, executor, planned)
    value = runner.run(*args)
    runner.assert_complete()
    return value, {"device": runner.device_calls, "host": dict(runner.host_calls),
                   "verified_mlir_operations": runner.visited}


@torch.inference_mode()
def replay(args, executor):
    validate_bundle(args.bundle)
    args.output.mkdir(parents=True, exist_ok=False)
    bundle_hash = digest(args.bundle / "bundle.json")
    policy_hash = digest(args.graphs / "export/manifest.json")
    refdir = args.eager_device
    eager = json.loads((refdir / "result.json").read_text())
    setup = json.loads((refdir / "setup.json").read_text())
    truth = load_file(str(refdir / "actions.safetensors"))
    if eager["artifact_sha256"] != digest(refdir / "actions.safetensors") or eager["setup_sha256"] != digest(refdir / "setup.json"):
        raise ValueError("invalid eager device receipt")
    if setup["observation_sha256"] != digest(args.observation):
        raise ValueError("source observation differs from the eager replay")
    pref, pplan, pfixture, pmlir = read_program(args.graphs / "prefix", bundle_hash, policy_hash)
    step, splan, sfixture, smlir = read_program(args.graphs / "denoise", bundle_hash, policy_hash)
    with np.load(args.observation) as raw:
        img, tokens, state, x = [torch.from_numpy(raw[key]) for key in ("image","language_tokens","state","noise")]
    for field, value in zip(pfixture, [img.bfloat16(), tokens, state.bfloat16()]):
        torch.testing.assert_close(field, value, atol=0, rtol=0)
    torch.testing.assert_close(sfixture[0], x, atol=0, rtol=0)
    prefix_kv, evidence = checked_run(pref, pplan, executor, pfixture)
    if len(prefix_kv) + 4 != len(sfixture):
        raise ValueError("exported prefix-cache/denoiser ABI is inconsistent")
    report = {"source_bundle_sha256": bundle_hash, "export_manifest_sha256": policy_hash,
              "source_phase_mlir_sha256": {"prefix": pmlir, "denoise": smlir}, "prefix": evidence,
              "live_kv_sha256": [tensor_digest(kv) for kv in prefix_kv], "steps": []}
    if digest(refdir / "steps.json") != eager["steps_sha256"]:
        raise ValueError("per-step source evidence differs from its receipt")
    writes = json.loads((refdir / "steps.json").read_text())
    count = setup["expected_denoise_steps"]
    dt = -1.0 / count
    for i in range(count):
        time = torch.tensor([1.0 + i * dt], dtype=torch.float32)
        # Mask and positions depend only on the original observation. Every K/V
        # and every x_t comes from this run, including the Euler feedback.
        velocity, records = checked_run(step, splan, executor, [x, time, *sfixture[2:4], *prefix_kv])
        if (tensor_digest(x), tensor_digest(velocity)) != (writes[i]["input_sha256"], writes[i]["velocity_sha256"]):
            raise ValueError(f"compiled step {i} differs from the original quantized model at x_t or v_t")
        report["steps"].append({"step": i, "t": time.tolist(), "x_t_sha256": tensor_digest(x),
                                "velocity_sha256": tensor_digest(velocity), **records})
        x = x + dt * velocity
    decode = args.graphs / "action_decode"
    authorization = json.loads((decode / "receipt.json").read_text())
    if (digest(decode / "model.pt2") != authorization["pt2_sha256"]
            or digest(decode / "model.mlir") != authorization["mlir_sha256"]
            or authorization["source_stats_sha256"] != digest(args.stats)):
        raise ValueError("action decoder source graph or input statistics differ from its receipt")
    actions, physical = torch.export.load(decode / "model.pt2").module()(x)
    report["source_phase_mlir_sha256"]["action_decode"] = authorization["mlir_sha256"]
    output = {"flow": x.contiguous(), "policy_actions": actions.clone(), "dataset_actions": physical.contiguous()}
    for key, computed in output.items():
        if not torch.equal(computed.view(torch.int32), truth[key].view(torch.int32)):
            raise ValueError(f"{key} differs from original policy device run")
    save_file(output, str(args.output / "actions.safetensors"))
    report["output"] = {"sha256": digest(args.output / "actions.safetensors"),
                        "dataset_actions_sha256": tensor_digest(physical), "shape": list(physical.shape)}
    report["status"] = "passed"
    report["execution"] = executor.receipt()
    write(args.output / "result.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exporter", "graphs", "bundle", "eager-device", "observation", "stats", "spec", "cache", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    options = p.parse_args()
    exporter(options.exporter)
    engine = ModelExecutor(options.spec, options.cache)
    try:
        replay(options, engine)
    finally:
        engine.close()
