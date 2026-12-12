"""Authored image admission runs the independent delay-floor and DMA ring checks on final bytes."""

import os

import pytest

from atlas_mlir_native.families import source_family


@pytest.mark.parametrize(("fault", "refusal"), ((None, None), ("delay", "delay floor check failed"),
                                                ("wait", "DMA ring order check failed")))
def test_cast_image_admission_runs_the_independent_checks(monkeypatch, fault, refusal):
    import struct

    from merlin.contracts import isa

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native import exact_float_device
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.authored_images import ImageSelection

    for name in ("ATLAS_OOT_BIN_DIR", "MERLIN_OOT_DESIGN"):
        assert os.getenv(name), f"set {name}"
    design = deployment_design(None)
    modes = design.isa["instructions"]
    compile_source = exact_float_device.compile_source

    def faulty(name, operands):
        if fault == "delay" and name == "DELAY":
            return name, dict(operands, cycles=0)
        if fault == "wait" and "WAIT" in name:
            return "DELAY", dict(cycles=0)
        return name, operands

    def built(*args, destination, **kwargs):
        manifest = compile_source(*args, destination=destination, **kwargs)
        program = destination / "program.bin"
        words = [isa.decode(modes, word) for (word,) in struct.iter_unpack("<I", program.read_bytes())]
        changed = [faulty(*word) for word in words]
        assert fault is None or changed != words
        program.write_bytes(b"".join(struct.pack("<I", isa.encode(modes, *word)) for word in changed))
        return manifest

    monkeypatch.setattr(exact_float_device, "compile_source", built)
    tiles = ImageSelection(design, bin_dir()).candidates
    row = source_family("aten.to.dtype", "f32_to_bf16")
    if refusal:
        with pytest.raises(ValueError, match=refusal):
            _cast_phase(tiles, row, (64,), "faulty_cast")
    else:
        _cast_phase(tiles, row, (64,), "checked_cast")
        assert len(tiles) == 1
