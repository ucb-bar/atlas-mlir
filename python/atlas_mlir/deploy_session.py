"""Package an authenticated two-phase causal session with the Atlas ELF gate."""

import json
from pathlib import Path

import numpy as np

from atlas_mlir import deployment_gate, deployment_kit, deployment_link
from atlas_mlir.deploy import Refusal, check_hashes, digest, safe_path
from atlas_mlir_native.export_loader import (
    SESSION_BUNDLE, SESSION_EXPORT, SESSION_PHASES as PHASES, SESSION_SOURCES, _json, load_export,
)


EVALUATOR = Path(__file__).resolve().parents[1] / "atlas_mlir_native/checkpoint_oracle.py"


def session_root(export):
    root = export.parent if export.name in ("export", "fx") else export
    captures = [f"{phase}/fx_manifest.json" for phase in PHASES]
    if all(safe_path(root / name).is_file() for name in (SESSION_EXPORT, SESSION_BUNDLE, *captures)):
        from atlas_mlir_native.native_fx import verify_phase

        hashes = source_files(root)
        for phase in PHASES:
            verify_phase(root / phase, hashes[str(root / SESSION_BUNDLE)], hashes[str(root / SESSION_EXPORT)], phase=phase)
        receipt = _json(safe_path(root / "reference/reference.json"))
        export_manifest = _json(safe_path(root / SESSION_EXPORT))
        checkpoint = export_manifest.get("model", {}).get("checkpoint", {}).get("files", {}).get("model.safetensors", {})
        if (not checkpoint.get("sha256") or receipt.get("checkpoint_sha256") != checkpoint["sha256"]
                or receipt.get("source_sha256") != {name: hashes[str(root / name)] for name in SESSION_SOURCES}
                or receipt.get("snapshot_sha256") != {
                    phase: hashes[str(root / f"reference/{phase}.safetensors")] for phase in PHASES}
                or receipt.get("evaluator_sha256") != hashes[str(EVALUATOR)]):
            raise Refusal("checkpoint reference differs from the authenticated session")
        check_hashes(hashes)
        return root, hashes
    path = safe_path(root / "phases.json")
    if path.is_file():
        manifest = _json(path)
        if manifest.get("schema") == "atlas.phase_export.v1":
            rows = manifest.get("phases")
            if (not isinstance(rows, list) or len(rows) != len(PHASES)
                    or any(not isinstance(row, dict) or row.get("name") not in PHASES for row in rows)
                    or rows[0]["name"] == rows[1]["name"]):
                raise Refusal("invalid phase export metadata")
            for phase in PHASES:
                inventory = safe_path(root / phase / "bundle_manifest.json")
                if not inventory.is_file():
                    raise Refusal("separate phases require a verified exporter session binding")
                capture = load_export(root / phase)
                if not {SESSION_EXPORT, "fx/fx_manifest.json", "verify_bundle.json"} <= _json(inventory)["files"].keys():
                    raise Refusal(f"{phase} verification receipt is not bound to its capture")
                capture.verify_unchanged()
            raise Refusal("separate phases require a verified exporter session binding")


def source_files(root):
    members = [root / SESSION_BUNDLE, root / SESSION_EXPORT,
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
    import torch
    from safetensors.torch import load_file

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


def _f2_memory(profile):
    from atlas_mlir.deployment_pmu import deploy_memory

    memory = deploy_memory(profile)
    if memory is None:
        raise Refusal("F2 publication requires a staged F2 memory profile")
    return memory


def publish_f2(mixed, out, *, profile, design):
    from atlas_mlir.deploy import board_settings
    from atlas_mlir.toolchain import bin_dir, data_root
    from atlas_mlir_native.authored_application import publish_application

    settings = board_settings("ddr", f2_pmu=True)
    publish_application(mixed, design, out / "compiled" / "application",
                        clock=settings["clock_hz"], binaries=bin_dir(), runtime=data_root() / "runtime",
                        target_memory=_f2_memory(profile))


class SessionStages:
    bind = staticmethod(deployment_gate.bind)
    exact = staticmethod(deployment_gate.exact)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)

    def __init__(self, profile, design, hashes):
        self.profile = profile
        self.design = design
        self.hashes = hashes

    def admit(self, export, out):
        from atlas_mlir.toolchain import bin_dir
        from atlas_mlir_native.authored_images import ImageSelection
        from atlas_mlir_native.compose_native import prepare_session

        selection = ImageSelection(self.design, bin_dir(), target_memory=_f2_memory(self.profile))
        mixed, tokens = prepare_session(export, out, image_selection=selection)
        check_hashes(self.hashes)
        return mixed, tokens, out, self.hashes

    def build(self, arguments):
        mixed, _tokens, out, _hashes = arguments
        publish_f2(mixed, out, profile=self.profile, design=self.design)

    def measure(self, context, arguments):
        from atlas_mlir_native.authored_application import _dtype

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

    def objects(self, context):
        deployment_link.objects(context)
        return deployment_link.with_simulation_objects(context)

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
