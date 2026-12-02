"""Package an authenticated two-phase TinyLlama session with the Atlas ELF gate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atlas_mlir import deployment_gate, deployment_kit, deployment_link
from atlas_mlir.deploy import Refusal, check_hashes, deploy, digest, safe_path
from atlas_mlir_native.authored_application import _dtype
from compose_native import prepare_session, publish_f2


PHASES = ("prefill", "decode")
EVALUATOR = Path(__file__).resolve().with_name("checkpoint_oracle.py")


def source_files(root):
    members = [root / "model2mlir/bundle.json", root / "export/manifest.json",
               root / "reference/reference.json", EVALUATOR]
    for phase in PHASES:
        path = root / phase
        members += [path / name for name in ("model.pt2", "fixtures.safetensors", "parity.json",
                                             "fx_manifest.json", "verification.json",
                                             "model2mlir/model.mlir", "model2mlir/import.json")]
        members += [root / f"model2mlir/programs/{phase}/inputs.npz",
                    root / f"reference/{phase}.safetensors"]
    return {str(path): digest(path) for path in members}


def checkpoint_outputs(root, tokens):
    receipt = json.loads(safe_path(root / "reference/reference.json").read_text())
    if (receipt.get("oracle") != "upstream reference_hw RefQuantLinear + patched attention, ipt_linear_bits variant=model47"
            or not receipt.get("reference_contractions")):
        raise Refusal("independent checkpoint reference identity missing")
    expected = {}
    for phase in PHASES:
        if not np.array_equal(receipt["input_ids"][phase], tokens[phase]):
            raise Refusal(f"checkpoint inputs differ from the authenticated {phase} tokens")
        snapshot = load_file(str(safe_path(root / f"reference/{phase}.safetensors")))
        if set(snapshot) != {"logits", "cache"}:
            raise Refusal(f"unexpected checkpoint output inventory for {phase}")
        if any(value.dtype != torch.bfloat16 for value in snapshot.values()):
            raise Refusal(f"checkpoint requires BF16 outputs for {phase}")
        for value in (snapshot["logits"], *snapshot["cache"]):
            expected[f"output_{len(expected)}"] = value.contiguous().view(torch.uint16).numpy()
    return receipt, expected


class SessionStages:
    bind = staticmethod(deployment_gate.bind)
    exact = staticmethod(deployment_gate.exact)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)
    objects = staticmethod(deployment_link.objects)

    def admit(self, export, out):
        hashes = source_files(export)
        mixed, tokens = prepare_session(export, out)
        check_hashes(hashes)
        return mixed, tokens, out, hashes

    def build(self, arguments):
        mixed, _tokens, out, _hashes = arguments
        publish_f2(mixed, out)

    def measure(self, context, arguments):
        mixed, tokens, out, hashes = arguments
        program = out / "program.json"
        inputs = []
        for slot, array in zip(mixed.adapter.inputs, mixed.adapter.fixture, strict=True):
            dtype, shape = _dtype(mixed.adapter.slots[slot])
            inputs.append((dtype, tuple(shape), np.ascontiguousarray(array).tobytes()))
        context["session_invocation"] = deployment_gate.SessionInvocation(
            program, tuple(inputs), {**hashes, str(program): mixed.program_sha256,
                                    str(out / "program.mlir"): mixed.source_mlir_sha256}, EVALUATOR)
        context["session_tokens"] = tokens

    def reference(self, context):
        session = context["session_invocation"]
        check_hashes(session.source_hashes)
        out = context["out"]
        root = context["export"]
        reference = out / "reference"
        reference.mkdir()
        receipt, expected = checkpoint_outputs(root, context["session_tokens"])
        archive = reference / "expected.npz"
        np.savez(archive, **expected)
        rules = out / "target-rules.json"
        rules.write_text(json.dumps({"reference": receipt["oracle"], "carriers": context["settings"]["carriers"]}) + "\n")
        record = {
            "status": "EXPECTED",
            "mode": "independent_checkpoint",
            "checkpoint": receipt,
            "ordinary_framework_kernels_called": True,
            "compiler_arithmetic_or_emitted_program_inputs": False,
            "target_rules_sha256": digest(rules),
            "expected_sha256": digest(archive),
            "implementation_sha256": {EVALUATOR.name: session.source_hashes[str(EVALUATOR)]},
            "outputs": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                        for name, value in expected.items()},
        }
        (reference / "reference.json").write_text(json.dumps(record, indent=2) + "\n")
        check_hashes(session.source_hashes)
        context["reference"] = reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="verified phase captures and independent checkpoint outputs")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(deploy(args.source, out=args.out, f2_pmu=True, stages=SessionStages()))
