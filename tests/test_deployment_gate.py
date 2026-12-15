import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_mlir import deployment_gate
from atlas_mlir.deploy import Refusal, digest


@pytest.mark.parametrize(
    "values, offsets",
    [([1] * 8, (3, 19, 31)), ([0, 0, 1, 0], (11,)), ([0] * 8, ())],
)
def test_sign_offsets_use_nonzero_elements_of_the_bound_input(tmp_path, values, offsets):
    prefix = b"prefix"
    (tmp_path / "window.bin").write_bytes(
        prefix + b"".join(value.to_bytes(4, "little") for value in values) + b"suffix"
    )
    row = dict(address=0x1000 + len(prefix), bytes=4 * len(values), type={"shape": [len(values)]})
    assert deployment_gate._sign_offsets(tmp_path, {"window": {"address": 0x1000}}, row) == offsets


@pytest.mark.parametrize(
    "outcomes, offsets",
    [
        (["positive execution was not EXACT"], [None]),
        (["negative byte flip did not influence a declared output"] * 4, [None, 3, 19, 31]),
        (["negative byte flip did not influence a declared output"] * 2 + [None], [None, 3, 19]),
    ],
)
def test_exact_retries_only_a_noninfluential_flip(tmp_path, monkeypatch, outcomes, offsets):
    bundle = tmp_path / "bundle"
    handoff = bundle / "application" / "handoff"
    handoff.mkdir(parents=True)
    out = tmp_path / "deploy"
    out.mkdir()
    row = dict(id="input", index=0, address=0x1000, bytes=32, type={"shape": [8]})
    deployment = dict(inputs=[row], window={"address": row["address"]}, provider={"images": []})
    manifest = bundle / "manifest.json"
    manifest.write_text(json.dumps({"deployment": deployment}))
    window = bundle / "window.bin"
    window.write_bytes(b"\x01\x00\x00\x00" * 8)
    checker = tmp_path / "checker.py"
    checker.touch()
    monkeypatch.setenv("ATLAS_MODEL_CHECKER_PYTHON", sys.executable)
    monkeypatch.setattr(
        deployment_gate, "checker_inputs", lambda: (checker, tmp_path, {str(checker): digest(checker)})
    )
    monkeypatch.setattr(deployment_gate, "_case", lambda *args: [])

    tried = []

    def run(command, *, stdout, stderr):
        offset = int(command[command.index("--flip-offset") + 1]) if "--flip-offset" in command else None
        outcome = outcomes[len(tried)]
        tried.append(offset)
        if outcome is not None:
            stdout.write(outcome)
            return SimpleNamespace(returncode=1)

        output = Path(command[command.index("--out") + 1])
        build = {}
        for directory, name, key in (
            (handoff, "capsule_combined.c", "generated_source_sha256"),
            (handoff, "capsule_combined.h", "generated_header_sha256"),
            (handoff, "deployment_adapter.h", "adapter_header_sha256"),
            (output, "model-shim.c", "shim_sha256"),
            (output, "application.so", "library_sha256"),
        ):
            path = directory / name
            path.write_text(name)
            build[key] = digest(path)
        (handoff / "abi.json").write_text("{}")
        (output / "host-build.json").write_text(json.dumps(build))
        changed = output / "mutated.bin"
        data = bytearray(window.read_bytes())
        before = data[offset]
        data[offset] ^= 128
        changed.write_bytes(data)
        flip = dict(input_index=0, input_name="input", input_byte_offset=offset, window_byte_offset=offset,
                    address=row["address"] + offset, xor_mask=128, before_byte=before, after_byte=data[offset],
                    window_before_sha256=digest(window), window_after_sha256=digest(changed),
                    input_before_sha256=digest(window), input_after_sha256=digest(changed), changed_byte_count=1)
        (output / "negative-byte-flip.json").write_text(json.dumps(flip))
        pin = deployment_gate.PENGUIN_PIN
        record = dict(schema="atlas.model_check.v1", status="PASS", checker_sha256=digest(checker),
                      bundle_manifest_sha256=digest(manifest), positive={"result": "EXACT"},
                      negative={"result": "MISMATCH", "first_mismatch": {"offset": 0}},
                      model_revision=pin, backend="penguin-perfmodel", reference_model="penguin-perfmodel",
                      model_checkout=dict(revision=pin, clean=True, status_porcelain="", numerics="rtl",
                                          hardware="atlas"),
                      instruction_images=[], build=build, byte_flip=flip, same_application_library=True,
                      same_instruction_images=True, independent_expected_unchanged=True)
        Path(command[command.index("--receipt") + 1]).write_text(json.dumps(record))
        stdout.write("PASS")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(deployment_gate.subprocess, "run", run)
    context = dict(bundle=bundle, out=out, bound_hashes={})
    if outcomes[-1] is None:
        gate = deployment_gate.exact(context)
        assert json.loads(gate.receipt.read_text())["byte_flip"]["input_byte_offset"] == offsets[-1]
    else:
        with pytest.raises(Refusal, match="bound model execution refused"):
            deployment_gate.exact(context)
    assert tried == offsets
    for attempt, outcome in enumerate(outcomes[:-1]):
        suffix = "first-flip" if attempt == 0 else f"flip-{attempt}"
        assert (out / f"exact-{suffix}").is_dir()
        assert (out / f"exact-{suffix}.log").read_text() == outcome
    assert (out / "exact.log").read_text() == (outcomes[-1] or "PASS")


def test_frozen_linear(tmp_path):
    import os
    import runpy

    import torch

    from atlas_mlir.deploy import deploy
    from atlas_mlir_native.torchao_linear import export_linear

    root = Path(__file__).resolve().parents[1]
    spec = Path(os.environ.get("MERLIN_OOT_DESIGN", root.parent / "merlin/examples/designs/atlas/spec"))
    example = runpy.run_path(str(root / "examples/export_torchao_linear.py"))["example"]
    model, samples = example()
    weight = model[0].weight.detach().clone()
    out = tmp_path / "input"
    export_linear(model, samples, spec, out)
    from algos.granularity import panel_scale_exp
    from reference.ref_numerics import e4m3_vpack

    saved = torch.export.load(out / "fx/model.pt2")
    assert list(dict(saved.named_parameters())) == ["0.bias"]
    buffers = dict(saved.named_buffers())
    ws = panel_scale_exp(weight, 32, "ref")
    assert ws.unique().numel() == 2
    assert torch.equal(buffers["0.weight_scale_exp"], ws)
    assert torch.equal(buffers["0.weight_codes"], e4m3_vpack(weight, ws))
    deployed = deploy(out, out=tmp_path / "deploy")
    check = json.loads((deployed / "check.json").read_text())
    positive, negative = check["positive"], check["negative"]
    for run in (positive, negative):
        assert run["bind_status"] == run["run_status"] == 0
        assert run["launch_count"] > 0
    assert positive["result"] == "EXACT" and positive["outputs"][0]["bytes"] == 32 * 64 * 2
    assert any((deployed / "exact/positive" / positive["outputs"][0]["path"]).read_bytes())
    assert check["byte_flip"]["changed_byte_count"] == 1
    assert check["same_instruction_images"] and check["independent_expected_unchanged"]
    assert negative["result"] == "MISMATCH" and negative["first_mismatch"]
    program = json.loads((deployed / "compiled/mixed/program.json").read_text())
    quantize, linear = program["instructions"]
    assert [quantize["op"], linear["op"]] == ["atlas.quantize_act", "atlas.qlinear"]
    assert quantize["target"] == linear["target"] == "device"
    assert len(quantize["writes"]) == 2 and quantize["writes"] == linear["reads"][:2]
