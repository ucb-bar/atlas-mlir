"""Execute the complete native FP8 source graphs with live prefix KV, flow state and action decode."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from atlas_mlir_native.mixed import compile_mixed, load_mixed
from atlas_mlir_native.model_executor import ModelExecutor
from m2m.bundle import validate_bundle
from merlin.runtime import link_calls
from run_smolvla import digest, exporter, tensor_digest, write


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
    def phase(name, **checks):
        source = args.graphs / name
        destination = args.output / "mixed" / name
        compile_mixed(source, destination, design=executor.design, **checks)
        return load_mixed(source, destination)

    checks = {"bundle_sha": bundle_hash, "policy_sha": policy_hash}
    pref, step = phase("prefix", **checks), phase("denoise", **checks)
    pfixture, sfixture = pref.fixture, step.fixture
    with np.load(args.observation) as raw:
        img, tokens, state, x = [torch.from_numpy(raw[key]) for key in ("image","language_tokens","state","noise")]
    for field, value in zip(pfixture, [img.bfloat16(), tokens, state.bfloat16()]):
        torch.testing.assert_close(field, value, atol=0, rtol=0)
    torch.testing.assert_close(sfixture[0], x, atol=0, rtol=0)
    report = {"source_bundle_sha256": bundle_hash, "export_manifest_sha256": policy_hash,
              "source_phase_mlir_sha256": {"prefix": pref.source_mlir_sha256, "denoise": step.source_mlir_sha256},
              "steps": []}

    def encode(values, device):
        prefix_kv, report["prefix"] = pref.run(values, device)
        if len(prefix_kv) + 4 != len(sfixture):
            raise ValueError("exported prefix-cache/denoiser ABI is inconsistent")
        report["live_kv_sha256"] = [tensor_digest(kv) for kv in prefix_kv]
        return (prefix_kv,)

    if digest(refdir / "steps.json") != eager["steps_sha256"]:
        raise ValueError("per-step source evidence differs from its receipt")
    writes = json.loads((refdir / "steps.json").read_text())
    count = setup["expected_denoise_steps"]
    dt = -1.0 / count
    def denoise(values, device, *, index):
        current, prefix_kv = values
        time = torch.tensor([1.0 + index * dt], dtype=torch.float32)
        velocity, records = step.run([current, time, *sfixture[2:4], *prefix_kv], device)
        current_digest, velocity_digest = tensor_digest(current), tensor_digest(velocity)
        if (current_digest, velocity_digest) != (writes[index]["input_sha256"], writes[index]["velocity_sha256"]):
            raise ValueError(f"compiled step {index} differs from the original quantized model at x_t or v_t")
        report["steps"].append({"step": index, "t": time.tolist(), "x_t_sha256": current_digest,
                                "velocity_sha256": velocity_digest, **records})
        return (velocity,)

    def euler(values, _device):
        current, velocity = values
        return (current + dt * velocity,)

    decode = args.graphs / "action_decode"
    authorization = json.loads((decode / "receipt.json").read_text())
    if (digest(decode / "model.pt2") != authorization["pt2_sha256"]
            or digest(decode / "model.mlir") != authorization["mlir_sha256"]
            or authorization["source_stats_sha256"] != digest(args.stats)):
        raise ValueError("action decoder source graph or input statistics differ from its receipt")
    decoder = phase("action_decode")
    def decode_actions(values, device):
        outputs, report["action_decode"] = decoder.run(values, device)
        return outputs

    # The observation and noise are external. Each velocity and next flow value is
    # produced in this session, and every denoiser reads the same live prefix cache.
    observation_slots = [f"prefix.{name}" for name in pref.manifest["inputs"]]
    calls = [("prefix", observation_slots, ["prefix_kv"], encode)]
    for index in range(count):
        current, velocity = f"x{index}", f"velocity{index}"
        calls.append((f"denoise{index}", [current, "prefix_kv"], [velocity], partial(denoise, index=index)))
        calls.append((f"euler{index}", [current, velocity], [f"x{index + 1}"], euler))
    last = f"x{count}"
    calls.append(("action_decode", [last], ["actions", "physical"], decode_actions))
    frame = dict(zip(observation_slots, pfixture, strict=True), x0=x)
    session = link_calls(calls, inputs=frame, returns=[last, "actions", "physical"])
    session.run(frame, executor)
    x, actions, physical = frame[last], frame["actions"], frame["physical"]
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
