"""Capture the complete prefix and denoising-step native FP8 graphs from the pinned exporter."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_smolvla import digest, exporter


def main(args):
    exporter(args.exporter)
    from eval_policy import load_policy
    from exporter import fx_export as fx, load_quantized, quant_export
    from m2m.bundle import validate_bundle
    from quant_modes import quantize

    model, cfg = load_policy(str(args.checkpoint), "cpu", torch.bfloat16, no_compile=True)
    validate_bundle(args.bundle)
    programs = json.loads((args.bundle / "bundle.json").read_text())["programs"]
    origin = next(p for p in programs if p["name"] == "prefix_encode")
    source = args.bundle / origin["dir"]
    with np.load(source / "inputs.npz") as inputs, np.load(args.observation) as original:
        x = [torch.from_numpy(inputs[key]) for key in ("image", "image_mask", "lang_tokens", "lang_masks", "state")]
        for value, name in zip(x, ("image", "image_mask", "language_tokens", "language_mask", "state"), strict=True):
            torch.testing.assert_close(value, torch.from_numpy(original[name]), atol=0, rtol=0)
        noise = torch.from_numpy(original["noise"])
    policy_path = args.out / "export/policy.json"
    if args.phase == "weights":
        policy_path.parent.mkdir(parents=True, exist_ok=False)
        report = quantize(model, "reference_hw", options={"mxu": "ipt", "mxu_impl": "torch", "crosscheck": "off"})
        quant_export.export(model, policy_path.parent, mode="reference_hw", report=report, algo=None,
                            algo_spec="none", options={"mxu": "ipt", "mxu_impl": "torch", "crosscheck": "off"},
                            device="cpu", model_record={"kind": "lerobot_policy", "id": str(args.checkpoint),
                            "dtype": "bf16", "checkpoint": quant_export.checkpoint_record(str(args.checkpoint))})
        return
    model, _, _ = load_quantized.load_quantized(str(args.checkpoint), policy_path.parent, "cpu", build=lambda: model,
                                                mode="ref_conv", options={})
    img, imask, tokens, lmask, state = x
    observations = [([image.bfloat16()], [imask], tokens, lmask, state.bfloat16(), noise,
                     torch.tensor([time], dtype=torch.float32))
                    for image, time in ((img, 1.), (img.flip(-1), 0.9))]
    pref, step = fx.smolvla_phase_cases(model, 1, observations)
    cases = pref if args.phase == "prefix" else step
    cases = [tuple(value.detach().contiguous().clone() for value in case) for case in cases]
    boundary = fx.SmolVLAPrefix(model, 1).eval() if args.phase == "prefix" else fx.SmolVLADenoiseStep(model).eval()
    origin = {"model2mlir_bundle_sha256": digest(args.bundle / "bundle.json"),
              "source_export_sha256": digest(policy_path.parent / "manifest.json"),
              "source_observation_sha256": digest(args.observation), "phase": args.phase,
              "verification_cases": ["original frame", "same frame mirrored horizontally, time=0.9"]}
    with torch.no_grad():
        report = fx.capture_fx(boundary, cases, args.out / args.phase, policy=json.loads(policy_path.read_text()),
                               native_fp8="uint8", strict=True, fresh_process=False, provenance=origin)
    print(report["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("weights", "prefix", "denoise"))
    for name in ("checkpoint", "exporter", "bundle", "observation", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    main(parser.parse_args())
