"""Static NCHW windows preserve BF16 words and require a private layout chain."""
import pytest
import torch

from atlas_mlir_native.authored_windows import window_sites


class Patches(torch.nn.Module):
    def forward(self, x):
        image = torch.nn.functional.pad(x, (1, 2, 0, 1))
        patches = torch.nn.functional.unfold(image, (2, 3), dilation=(2, 1), stride=(1, 2))
        return patches.permute(0, 2, 1).reshape(-1, 18)


def test_private_patches():
    graph = torch.export.export(Patches(), (torch.empty(2, 3, 6, 7, dtype=torch.bfloat16),)).graph
    claim, = window_sites(graph.nodes).values()
    assert claim["padding"] == [1, 2, 0, 1]
    assert claim["output"] == [5, 4]
    patches = next(n for n in graph.nodes if str(n.target) == "aten.im2col.default")
    output = next(n for n in graph.nodes if n.op == "output")
    output.args = ((*output.args[0], patches),)
    assert not window_sites(graph.nodes)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_no_narrowing(dtype):
    graph = torch.export.export(Patches(), (torch.empty(2, 3, 6, 7, dtype=dtype),)).graph
    assert not window_sites(graph.nodes)


def test_prepared_window_requires_original_indices_and_image(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text
    from atlas_mlir_native.mixed_authored import AuthoredSource

    args = (torch.ones(2, 3, 6, 7, dtype=torch.bfloat16),)
    saved = torch.export.export(Patches(), args)
    windows = window_sites(saved.graph.nodes)
    (site, claim), = windows.items()
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=None,
                                         source_results=((site, 0), (claim["source"], 0)))
    path = tmp_path / "windows.mlir"
    text = module_to_text(imported.module)
    path.write_text(text)

    design = SimpleNamespace(name="unit", sha256="a" * 64)

    def place(allowed):
        selection = SimpleNamespace(design=design, allows=lambda *args, **kw: allowed, onchip=False, optional={}, excluded=set())
        return AuthoredSource(path, arguments=imported.arguments, values=args,
                              receipt={"atlas": {"calls": [], "windows": windows}}, image_selection=selection)

    placed = place(True)
    command, = placed.commands
    search = placed.cover_search
    selected, = search["selected"]
    row, = (r for r in search["alternatives"] if r["id"] == selected)
    assert row["inputs"] == ["arg:0"] and len(row["ops"]) == len(search["baseline"]) > 1
    assert row["outputs"] == [f"op:{row['ops'][-1]}:0"]
    with monkeypatch.context() as m:
        (tmp_path / "global-opt").mkdir()
        (tmp_path / "global-opt/plan.json").write_text('{"placement":{"automatic":{}}}')
        m.setattr("atlas_mlir.toolchain.data_root", lambda: tmp_path)
        baseline = place(True)
        assert baseline.cover_search["selected"] == search["baseline"]
        assert all(item["target"] == "host" for item in baseline.commands)
    assert command["target"] == "device" and command["reads"] == ["arg0"]
    assert all(item["target"] == "host" for item in place(False).commands)
    changed = text.replace("value = 2 : i64", "value = 1 : i64", 1)
    assert changed != text
    path.write_text(changed)
    assert all(item["target"] == "host" for item in place(True).commands)


@pytest.mark.parametrize("pool", [False, True])
def test_window_words_and_mutation(pool):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_images import ImageSelection
    from atlas_mlir_native.window_image import window_phase

    model = torch.nn.MaxPool2d(3, 2) if pool else Patches()
    x = torch.arange(126).reshape(1, 3, 6, 7).to(torch.bfloat16)
    if pool:
        x = x[:, :1].contiguous()
        x[:, :, 3:, :] *= -1
        x[:, :, :3, :3] = -0.
        x[:, :, 1:3, 1:3] = 0.
        x.view(torch.int16)[0, 0, 0, 4:6] = torch.tensor([0x7f81, -47])
        x.view(torch.int16)[0, 0, 2, 6] = 0x7fc3
    else:
        x.view(torch.int16).flatten()[1:4] = torch.tensor([-32768, 0x7fc3, 1])
    claim, = window_sites(torch.export.export(model, (x,)).graph.nodes).values()
    tiles = ImageSelection(deployment_design(None), bin_dir()).candidates
    _, launches, traffic = window_phase(tiles, claim, "test", claim["output"][0])
    assert launches == [0]
    (_, image, ([src], dst), _, _), = tiles.values()
    binary = penguin_identity()['binary']
    for mutation in (False, True):
        if mutation:
            x.view(torch.uint8).flatten()[1] = 0x43
        raw = x.view(torch.int16).numpy().tobytes()
        expected = model(x).contiguous().view(torch.int16).numpy().tobytes()
        run = run_program(image, binary=binary, dram=[(src["address"], raw.ljust(src["bytes"], b"\0"))],
                          dump_dram=[(dst["address"], dst["bytes"])], interlocked=True)
        assert run.halted and run.dram[0][:len(expected)] == expected
        if pool:
            from atlas_mlir_native.reference_eval.evaluator import Tensor, _call

            source = Tensor(x.view(torch.uint16).numpy(), "bf16")
            ref = _call("aten.max_pool2d.default", [source, [3, 3], [2, 2]], {}, {"source_family": "max_pool2d"})
            assert ref.raw.tobytes() == expected
            assert ref.raw[0, 0, 0, 2] == 0x7fc0
        assert sum(event["bytes"] for event in run.dma) == traffic
        if mutation:
            assert sum(a != b for a, b in zip(original, raw, strict=True)) == 1 and expected != positive
        else:
            original, positive = raw, expected
