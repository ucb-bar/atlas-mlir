"""Run the complete captured torchvision ResNet-50 with live Atlas convolution and classifier results."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file
from torchvision.models import resnet50

from atlas_mlir_native.exporter_reference import SOURCE_REVISION, authenticate_reference_hw, sha


def tensor_sha(value):
    data = value.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def load_capture(bundle):
    from m2m.bundle import validate_bundle

    manifest = validate_bundle(bundle)
    if manifest["workload"]["name"] != "resnet50_v1_5" or manifest["workload"]["params"]["weights"] != "pretrained":
        raise ValueError("expected the pretrained ResNet-50 v1.5 workload")
    program, = manifest["programs"]
    if program["name"] != "forward" or manifest["format"] != "fp32":
        raise ValueError("expected the complete FP32 forward capture")
    root = bundle / program["dir"]
    tensors = load_file(root / "weights.safetensors")
    model = resnet50(weights=None).eval()
    state = {a["target"]: tensors[a["key"]] for a in program["arguments"] if a["kind"] in {"buffer", "parameter"}}
    model.load_state_dict(state, strict=True)
    input_arg, = [a for a in program["arguments"] if a["kind"] == "input"]
    with np.load(root / input_arg["source"], allow_pickle=False) as payload:
        image = torch.from_numpy(payload[input_arg["key"]])
    output_arg, = program["results"]
    with np.load(root / output_arg["golden"], allow_pickle=False) as payload:
        fp32 = torch.from_numpy(payload[output_arg["key"]])
    # Check the reconstructed host graph and all captured bindings against the
    # original FP32 capture before replacing any accelerator-supported operators.
    if not torch.equal(model(image), fp32):
        raise ValueError("reconstructed torchvision forward differs from captured FP32 logits")
    return model, image, fp32, program


def captured_products(bundle, program):
    """Read each contraction's module identity, operand order and extents from the captured SSA."""
    from m2m.ir.text import parse_module

    module = parse_module((bundle / program["dir"] / "model.mlir").read_text())
    products = []
    for op in module.walk():
        if op.name != "linalg.matmul":
            continue
        fqn = op.attributes["prov.fqn"].data
        aten = op.attributes["prov.aten"].data
        (rows, k), (inner, columns), output = [value.type.get_shape() for value in op.operands]
        if inner != k or tuple(output) != (rows, columns) or aten not in {
            "aten.convolution.default", "aten.addmm.default"
        }:
            raise ValueError(f"unrecognized captured contraction at {fqn}")
        # model2MLIR convolution is W[N,K] @ patches[K,M]. The device exposes
        # patches[M,K] @ W[N,K].T. FC already has the ordinary M,K,N orientation.
        m, n = (columns, rows) if aten == "aten.convolution.default" else (rows, columns)
        products.append({"site": fqn, "aten": aten, "m": m, "n": n, "k": k})
    return products


class DeviceContractions:
    """Atlas exporter backend accepting raw FP8 codes and per-operand scale exponents."""
    native_fp8 = True

    def __init__(self, executor):
        self.executor = executor
        self.calls = []

    def linear(self, x_q, s_x, w_q, s_w, dtype, site, role="linear"):
        from atlas_mlir_native.mxu1_capture import _restore

        x = x_q.reshape(-1, x_q.shape[-1]).contiguous()
        w = w_q.contiguous()
        sx, sw = int(s_x.item()), int(s_w.item())
        if x.dtype != torch.uint8 or w.dtype != torch.uint8 or not (-127 <= sx <= 127 and -127 <= sw <= 127
                and -133 <= sx + sw <= 127):
            raise ValueError("operand or exponent outside the model47 contract")
        raw = self.executor.contract(x, w)
        if raw.dtype != torch.bfloat16 or raw.shape != (len(x), len(w)):
            raise ValueError("device returned a different dtype or output extent")
        restored = torch.from_numpy(_restore(raw, sx + sw)).view(torch.bfloat16).to(dtype)
        self.calls.append({"site": site, "role": role, "m": len(x), "k": x.shape[1], "n": len(w),
                           "scale_exponents": [sx, sw], "lhs_fp8_sha256": tensor_sha(x),
                           "rhs_fp8_sha256": tensor_sha(w), "raw_bf16_sha256": tensor_sha(raw)})
        return restored.reshape(*x_q.shape[:-1], len(w))


def run(mode, bundle, exporter, out, spec, cache):
    from mxu.accum_backends import get_accumulator
    from reference.ref_attention import RefQuantConv2d, quantize_conv2d
    from reference.ref_profile import RefQuantLinear, quantize_reference

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"fresh output directory required: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), ExitStack() as resources:
        model, image, fp32, program = load_capture(bundle)
        products = captured_products(bundle, program)
        device = None
        if mode == "device":
            if spec is None or cache is None:
                raise ValueError("device run requires --spec and --cache")
            from atlas_mlir_native.model_executor import ModelExecutor
            executor = ModelExecutor(spec, cache)
            resources.callback(executor.close)
            device = DeviceContractions(executor)
        factory = (lambda: device) if device is not None else (lambda: get_accumulator("ipt", "torch"))
        conv, linear = quantize_conv2d(model, fm_factory=factory), quantize_reference(model, fm_factory=factory)
        census = program["aten_ops"]
        if (conv["quantized"] != census["aten.convolution.default"] or linear["quantized"] != census["aten.addmm.default"]
                or conv["untouched"] or linear["untouched"]):
            raise ValueError("source wrapper coverage differs from the model2MLIR contraction inventory")
        sites = []
        def record(name, value):
            sites.append({"site": name, "shape": list(value.shape), "output_sha256": tensor_sha(value)})
            with (out / "layers.jsonl").open("a") as progress:
                progress.write(json.dumps(sites[-1]) + "\n")
            print(f"{len(sites):2d} {name} {value.shape} {sites[-1]['output_sha256'][:12]}", flush=True)
        for name, child in model.named_modules():
            if isinstance(child, (RefQuantConv2d, RefQuantLinear)):
                child.register_forward_hook(lambda module, args, result, name=name: record(name, result))
        started = time.monotonic()
        logits = model(image)
        elapsed = time.monotonic() - started
        if device is not None:
            execution = device.executor.receipt()
            if len(execution["calls"]) != len(device.calls):
                raise ValueError("executor receipts differ from the number of live contractions")
            (out / "execution.json").write_text(json.dumps(execution, indent=2) + "\n")
    if logits.shape != fp32.shape or not torch.isfinite(logits).all() or len(sites) != conv["quantized"] + linear["quantized"]:
        raise ValueError("incomplete forward execution")
    if [x["site"] for x in products] != [x["site"] for x in sites]:
        raise ValueError("quantized wrapper execution differs from captured MLIR contraction order")
    if device is not None:
        for call, source in zip(device.calls, products, strict=True):
            if any(call[key] != source[key] for key in ("site", "m", "n", "k")):
                raise ValueError(f"device contraction differs from MLIR at {source['site']}")
    np.save(out / "logits.npy", logits.numpy(), allow_pickle=False)
    delta = logits.double() - fp32.double()
    receipt = {"schema": "atlas.resnet-model-forward.v1", "engine": mode, "source_profile": "reference_hw",
               "source_revision": SOURCE_REVISION, "source_files": exporter, "bundle_sha256": sha(bundle / "bundle.json"),
               "input_sha256": tensor_sha(image), "fp32_logits_sha256": tensor_sha(fp32),
               "logits_sha256": tensor_sha(logits), "logit_count": logits.numel(), "layers": sites,
               "captured_contractions": products, "aten_cpu_capability": torch.backends.cpu.get_cpu_capability(),
               "convolutions": conv["quantized"], "classifier_linears": linear["quantized"],
               "quantized_top1": int(logits.argmax()), "fp32_top1": int(fp32.argmax()),
               "fp32_max_abs_error": float(delta.abs().max()), "fp32_rmse": float(delta.square().mean().sqrt()),
               "forward_wall_seconds": elapsed}
    if device is not None:
        receipt["physical_contractions"] = device.calls
        receipt["execution_sha256"] = sha(out / "execution.json")
    (out / "forward.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def compare(reference, device, out):
    expected, actual = [json.loads((p / "forward.json").read_text()) for p in (reference, device)]
    if expected["engine"] != "reference" or actual["engine"] != "device":
        raise ValueError("comparison requires independent reference and live device runs")
    if sha(device / "execution.json") != actual["execution_sha256"]:
        raise ValueError("device execution differs from the recorded forward")
    for key in ("bundle_sha256", "input_sha256", "source_revision", "source_files", "fp32_logits_sha256", "captured_contractions", "layers"):
        if expected[key] != actual[key]:
            raise ValueError(f"captured or executed {key} differ")
    ref, got = [np.load(p / "logits.npy", allow_pickle=False) for p in (reference, device)]
    if any(v.dtype != np.float32 or v.shape != (1, 1000) for v in (ref, got)):
        raise ValueError("expected the complete FP32 classifier logits")
    if any(hashlib.sha256(v.tobytes()).hexdigest() != r["logits_sha256"] for v,r in ((ref,expected),(got,actual))):
        raise ValueError("output bytes differ from their receipts")
    np.testing.assert_array_equal(ref.view(np.uint32), got.view(np.uint32), strict=True)
    result = {"schema":"atlas.resnet-forward-comparison.v1", "bundle_sha256": actual["bundle_sha256"],
              "reference_receipt_sha256": sha(reference / "forward.json"), "device_receipt_sha256": sha(device / "forward.json"),
              "layers_exact":len(actual["layers"]), "logits_bitwise_exact":int(got.size), "logits_sha256":actual["logits_sha256"]}
    with out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")


def run_program(bundle, exporter, out, spec, cache):
    from atlas_mlir_native.model_executor import ModelExecutor
    from m2m.bundle import validate_bundle
    from program import execute, lower
    from atlas_mlir_native.mxu1_capture import recipe
    from merlin.oot.repository.hooks import admit_recipe

    manifest = validate_bundle(bundle)
    program, = manifest["programs"]
    if manifest["workload"]["name"] != "resnet50_v1_5" or manifest["format"] != "fp32" or program["name"] != "forward":
        raise ValueError("expected the complete ResNet-50 FP32 forward bundle")
    directory = bundle / program["dir"]
    out.mkdir(parents=True, exist_ok=False)
    source = directory / "model.mlir"
    graph = out / "program.mlir"
    graph.write_text(lower(source.read_text()) + "\n")
    weights = load_file(directory / "weights.safetensors")
    with np.load(directory / "inputs.npz", allow_pickle=False) as xs:
        arguments = []
        for row in program["arguments"]:
            if row["source"] == "weights.safetensors" and row["kind"] in ("parameter", "buffer"):
                arguments.append(weights[row["key"]].numpy())
            elif row["source"] == "inputs.npz" and row["kind"] == "input":
                arguments.append(xs[row["key"]])
            else:
                raise ValueError(f"unknown source argument {row}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    executor = ModelExecutor(spec, cache)
    device = DeviceContractions(executor)
    try:
        scheme_path = Path(__file__).resolve().parents[3] / "global-opt/quantization/schemes.json"
        policy = recipe(executor.design)
        reasons = admit_recipe(json.loads(scheme_path.read_text()), policy)
        if reasons or policy["quantizer"] != "atlas-torchao.ref_numerics.quantize":
            raise ValueError(f"quantizer or design not admitted by OOT scheme: {reasons}")
        (out / "recipe.json").write_text(json.dumps(policy, indent=2) + "\n")
        with torch.inference_mode():
            logits, trace, counts = execute(graph.read_text(), arguments, device)
        execution = executor.receipt()
    finally:
        executor.close()
    (out / "execution.json").write_text(json.dumps(execution, indent=2) + "\n")
    for physical, semantic in zip(execution["calls"], device.calls, strict=True):
        if (physical["mkn"] != [semantic[key] for key in ("m", "k", "n")]
                or physical["operand_sha256"] != [semantic["lhs_fp8_sha256"], semantic["rhs_fp8_sha256"]]
                or physical["output_sha256"] != semantic["raw_bf16_sha256"]):
            raise ValueError("emitted image readback differs from the host/device graph boundary")
    census = program["aten_ops"]
    device_sites = [entry["site"] for entry in trace if entry["physical_call"] is not None]
    if (len(device_sites) != census["aten.convolution.default"] + census["aten.addmm.default"]
            or len(trace) - len(device_sites) != census["aten._native_batch_norm_legit_no_training.default"]
            or logits.shape != (1, 1000) or logits.dtype != np.float32 or not np.isfinite(logits).all()):
        raise ValueError("whole-program source coverage, host shape or classifier output mismatch")
    np.save(out / "logits.npy", logits, allow_pickle=False)
    metadata = {"schema": "atlas.model2mlir-resnet-execution.v1", "source_revision": SOURCE_REVISION,
                "source_files": exporter, "bundle_sha256": sha(bundle / "bundle.json"), "source_sha256": sha(source),
                "program_sha256": sha(graph), "recipe_sha256": sha(out / "recipe.json"), "scheme_sha256": sha(scheme_path),
                "execution_sha256": sha(out / "execution.json"),
                "np_logits_sha256": sha(out / "logits.npy"), "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest(),
                "program_op_counts": counts, "calls": trace, "physical_contractions": device.calls}
    (out / "program.json").write_text(json.dumps(metadata, indent=2) + "\n")


def check_program(program_dir, reference_dir, device_dir, out):
    record = json.loads((program_dir / "program.json").read_text())
    for path, key in (("program.mlir", "program_sha256"), ("recipe.json", "recipe_sha256"),
                      ("execution.json", "execution_sha256"),
                      ("logits.npy", "np_logits_sha256")):
        if sha(program_dir / path) != record[key]:
            raise ValueError(f"mixed graph artifact changed: {path}")
    expected, control = [json.loads((p / "forward.json").read_text()) for p in (reference_dir, device_dir)]
    if expected["engine"] != "reference" or control["engine"] != "device":
        raise ValueError("expected distinct reference and native forwards")
    if any(r[key] != record[key] for r in (expected, control) for key in ("bundle_sha256", "source_files", "source_revision")):
        raise ValueError("mixed program and independent controls used different inputs")
    if control["physical_contractions"] != record["physical_contractions"]:
        raise ValueError("operand bytes, scales or raw device results differ by site")
    actual = np.load(program_dir / "logits.npy", allow_pickle=False)
    golden = np.load(reference_dir / "logits.npy", allow_pickle=False)
    if any(t.shape != (1, 1000) or t.dtype != np.float32 for t in (actual, golden)):
        raise ValueError("unexpected logits shape or dtype")
    np.testing.assert_array_equal(actual.view(np.uint32), golden.view(np.uint32), strict=True)
    if hashlib.sha256(golden.tobytes()).hexdigest() != expected["logits_sha256"]:
        raise ValueError("reference classifier output differs from its receipt")
    with out.open("x") as stream:
        json.dump({"program_sha256": record["program_sha256"], "execution_sha256": record["execution_sha256"],
                   "program_receipt_sha256": sha(program_dir / "program.json"), "eager_receipt_sha256": sha(device_dir / "forward.json"),
                   "reference_receipt_sha256": sha(reference_dir / "forward.json"),
                   "physical_contractions_exact": len(record["physical_contractions"]), "logits_exact": int(actual.size),
                   "logits_sha256": record["logits_sha256"]}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("reference", "device", "program"):
        cmd = commands.add_parser(mode)
        for flag in ("bundle", "out", "exporter") + (("spec", "cache") if mode != "reference" else ()):
            cmd.add_argument("--" + flag, type=Path, required=True)
    cmd = commands.add_parser("compare")
    for flag in ("reference", "device", "out"):
        cmd.add_argument("--" + flag, type=Path, required=True)
    cmd = commands.add_parser("check-program")
    for flag in ("program", "reference", "device", "out"):
        cmd.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args.reference, args.device, args.out)
    elif args.mode == "check-program":
        check_program(args.program, args.reference, args.device, args.out)
    elif args.mode == "program":
        run_program(args.bundle, authenticate_reference_hw(args.exporter), args.out, args.spec, args.cache)
    else:
        hashes = authenticate_reference_hw(args.exporter)
        run(args.mode, args.bundle, hashes, args.out, getattr(args, "spec", None), getattr(args, "cache", None))
