"""Exercise the independent producer on saved native FX, without a compiler or image."""
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from merlin.contracts import load_design
from merlin.verification.row_programs import RowPrograms
import pytest
from safetensors.torch import load_file, save_file
import torch


SOURCE = Path(__file__).resolve().parents[1] / 'python/atlas_mlir/exactness/goldens.py'
spec = importlib.util.spec_from_file_location('goldens', SOURCE)
goldens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(goldens)


def test_relu_clamps_only_bf16_sign_bits():
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    x = words.view(torch.bfloat16)
    graph = torch.export.export(torch.nn.ReLU(), (x,)).module()
    actual = goldens.replay(goldens.hardware(), graph).run(x).view(torch.int16)
    assert torch.equal(actual[:32768], words[:32768])
    assert not actual[32768:].any()
    assert not torch.equal(torch.relu(x).view(torch.int16), actual)
    exported = goldens.replay(goldens.hardware(), graph, depart=False).run(x).view(torch.int16)
    assert torch.equal(torch.relu(x).view(torch.int16), exported)


def test_a_cumulative_sum_of_short_rows_adds_each_prefix_pairwise():
    class Sums(torch.nn.Module):
        def forward(self, x):
            return x.cumsum(-1), x[..., :24].cumsum(-1), x.cumsum(0), x.repeat(1, 1, 2).cumsum(-1), x.float().cumsum(-1)

    rng = torch.Generator().manual_seed(5)
    x = (torch.randn(4, 64, 32, generator=rng) * 2. ** torch.randint(-20, 21, (4, 64, 32), generator=rng)).bfloat16()
    x[0, 0] = 2. ** -25  # One after the other these vanish below the FP32 step of 1. In pairs they pass the tie.
    x[0, 0, :2] = torch.tensor([1, 2. ** -8])
    graph = torch.export.export(Sums(), (x,)).module()
    engine = goldens.replay(goldens.hardware(), graph)
    actual, exported = engine.run(x), Sums()(x)
    # Atlas has no FP32 carry between tiles, and the export keeps the other sums.
    assert list(engine.rows) == ["cumsum", "cumsum_1"]
    assert all(map(torch.equal, actual[2:], exported[2:]))
    for row, value, fx in zip(engine.rows.values(), actual, exported):
        lanes = torch.arange(32)
        level = torch.stack([torch.where(lanes <= lane, x, 0) for lane in range(value.shape[-1])], -2).float()
        while level.shape[-1] > 1:
            level = level[..., ::2] + level[..., 1::2]
        assert torch.equal(value, level[..., 0].bfloat16())
        assert row["departure"] == goldens.CUMULATED and not row["approved_departure"] and row["program"] == "cumsum"
        assert row["words_changed"] == int((value != fx).sum()) and row["largest_bf16_steps"] <= 1
    assert engine.rows["cumsum"]["words_changed"] > 0 and actual[0][0, 0, -1] > exported[0][0, 0, -1] == 1


@pytest.mark.parametrize("shape, dtype, args, options, reason", [
    ((5, 32), torch.bfloat16, (-1,), {}, None),
    ((5, 32), torch.bfloat16, (1,), {}, None),
    ((5, 32), torch.bfloat16, (-1,), {"dtype": torch.bfloat16}, "an explicit dtype"),
    ((5, 32), torch.float32, (-1,), {}, "not torch.float32"),
    ((32,), torch.bfloat16, (0,), {}, "rank two or more"),
    ((0, 32), torch.bfloat16, (-1,), {}, "nonempty"),
    ((5, 32), torch.bfloat16, (0,), {}, "the last dimension, not 0 of 2"),
    ((5, 33), torch.bfloat16, (-1,), {}, "at most 32 lanes, not 33")])
def test_a_cumulative_sum_that_stays_on_the_host_names_its_condition(shape, dtype, args, options, reason):
    class Sum(torch.nn.Module):
        def forward(self, x):
            return x.cumsum(*args, **options)

    graph = torch.export.export(Sum(), (torch.zeros(shape, dtype=dtype),)).graph
    node, = (n for n in graph.nodes if n.target is torch.ops.aten.cumsum.default)
    refused = goldens.cumulative(node)
    assert refused is None if reason is None else reason in refused


def test_row_replay_preserves_the_hardware_overflow_and_rejects_changed_axes():
    x = torch.full((32, 32), -88.5, dtype=torch.bfloat16)
    aten = torch.ops.aten
    for target, bits in [(aten.sigmoid.default, 0x7f80), (aten.silu.default, 0xff80)]:
        actual = goldens._row(target, (x,), {})
        assert (actual.view(torch.uint16) == bits).all()
    with pytest.raises(ValueError, match="last-axis softmax"):
        goldens._row(aten.softmax.int, (x, 0), {})
    with pytest.raises(ValueError, match="unweighted"):
        goldens._row(aten.layer_norm.default, (x, [32], x[0]), {})


@pytest.mark.parametrize("tags, expected", [
    (("attn:q", "attn:k"), "attn"), (("", ""), "caller"), ((), "caller"),
    (("attn:q", "other:k"), "one attention site"), (("attn:k", "attn:q"), "one attention site"),
    (("attn:q", ""), "one attention site"), (("ghost:q", "ghost:k"), "ghost: missing policy"),
])
def test_a_product_takes_the_site_that_both_of_its_packs_name(tags, expected):
    hw, graph, atlas = goldens.hardware(), torch.fx.Graph(), torch.ops.atlas
    x, codes = graph.placeholder("x"), []
    for tag in tags or (None, None):
        pack = graph.call_function(atlas.quantize_act.default, (
            x, "dynamic", "head", "ref", None, "uint8", *([] if tag is None else [tag])))
        codes.append(graph.call_function(goldens.operator.getitem, (pack, 0)))
    calls = [graph.call_function(atlas.qk_matmul.default, (codes[0], 0, codes[1], 0))]
    if tags == ("attn:q", "attn:k"):
        p, v = (graph.call_function(goldens.operator.getitem, (graph.call_function(atlas.quantize_act.default, (
            x, "dynamic", "head", "ref", None, "uint8", tag)), 0)) for tag in ("attn:p", "attn:v"))
        v = graph.call_function(torch.ops.aten.transpose.int, (v, -1, -2))
        calls.append(graph.call_function(atlas.pv_matmul.default, (p, 0, v, 0)))
    if not any(tags):  # and no pack at all
        calls.append(graph.call_function(atlas.qk_matmul.default, (x, 0, x, 0)))
    for node in calls:  # the path of the caller
        node.meta["nn_module_stack"] = {"": ("caller", "")}
    policy = {"accumulate": {}, "sites": {name: {} for name in ("attn", "other", "caller")}}
    module = SimpleNamespace(graph=graph)
    if expected in policy["sites"]:
        assert {site for site, _ in goldens.select_units(hw, module, policy).values()} == {expected}
    else:
        with pytest.raises(ValueError, match=expected):
            goldens.select_units(hw, module, policy)


def test_units_are_named_without_the_export_wrapper():
    hw, graph = goldens.hardware(), torch.fx.Graph()
    call = torch.ops.atlas.qlinear.default
    policy = {'accumulate': {}, 'sites': {
        name: {'weight': {'codes': f'{name}.codes'}} for name in ('fc', 'model.fc')}}
    for name in policy['sites']:
        node = graph.call_function(call, (graph.placeholder('x'), 0, graph.get_attr(f'wrap.{name}.codes')))
        node.meta['nn_module_stack'] = {'': (f'wrap.{name}', '')}
    module = SimpleNamespace(graph=graph)
    assert [site for site, _ in goldens.select_units(hw, module, policy).values()] == ['fc', 'model.fc']
    node.meta['nn_module_stack'] = {'': ('model.fc', '')}
    with pytest.raises(ValueError, match='export wrapper prefix'):
        goldens.select_units(hw, module, policy)


def test_only_a_bias_or_a_residual_add_is_marked_approved():
    hw = goldens.hardware()
    rng = torch.Generator().manual_seed(3)

    class Adds(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight', torch.randint(0x30, 0x48, (32, 32), dtype=torch.uint8, generator=rng))
            self.register_buffer('exponent', torch.zeros(32, 1, dtype=torch.int32))
            self.register_buffer('bias', torch.randn(32, generator=rng).bfloat16())

        def forward(self, codes, x, y, shift):
            def layer(bias=None, codes=codes):
                return torch.ops.atlas.qlinear.default(
                    codes, self.exponent[0], self.weight, self.exponent, bias, 'bfloat16', 'atlas_e4m3')

            return (layer() + self.bias, x + layer(codes=codes.where(x > 0, codes | 1)), layer() + x,
                    x + y, x * y + y * x, layer() * (shift + 1) + shift, layer() * x + self.bias, layer() + shift,
                    layer(self.bias) + self.bias, layer() + layer(), layer() + x * y,
                    torch.add(layer(), x, alpha=2), layer().float() + x.float())

    args = (torch.randint(0x30, 0x48, (2, 32, 32), dtype=torch.uint8, generator=rng),
            *(torch.randn(n, 32, 32, generator=rng).bfloat16() for n in (2, 2, 1)))
    graph = torch.export.export(Adds(), args).module()
    adds = [n.name for n in graph.graph.nodes if n.target == torch.ops.aten.add.Tensor]
    assert len(adds) == 14
    assert goldens.named_adds(graph.graph) == {adds[0]: 'bias', adds[1]: 'residual_add'}
    engine = goldens.replay(hw, graph)
    engine.run(*args)
    # Truncation is approved for these two alone. A sum with a separate input is no residual.
    sums = {name: row for name, row in engine.rows.items() if row['program'] == 'add'}
    assert {name for name, row in engine.rows.items() if row['approved_departure']} == set(adds[:2])
    assert len(sums) == 13 and all(
        row['departure'] == (goldens.NAMED if name in adds[:2] else goldens.WIDE if name == adds[-1] else goldens.RULED)
        for name, row in sums.items())
    assert {row['departure'] for name, row in engine.rows.items() if name not in sums} == {goldens.EQUAL}


def test_bf16_sums_and_constants_use_penguin_arithmetic():
    hw = goldens.hardware()
    rng = torch.Generator().manual_seed(3)

    class Adds(torch.nn.Module):
        def forward(self, x, y, shift):
            return (x + y, shift[0] + x, x * y + x, x + 1, x * 1.702, torch.add(x, y, alpha=2), x.float() + y.float(),
                    shift[0, 0] + shift[0, 1], -x, x * shift, x - y, x.float() - y.float(), x - 3,
                    torch.sub(x, y, alpha=2))

    args = tuple(torch.randn(n, 32, 32, generator=rng).bfloat16() for n in (2, 2, 1))
    graph = torch.export.export(Adds(), args).module()
    adds = [n.name for n in graph.graph.nodes if n.target == torch.ops.aten.add.Tensor]
    engine = goldens.replay(hw, graph)
    actual, exported = engine.run(*args), Adds()(*args)
    assert [torch.equal(a, b) for a, b in zip(actual, exported, strict=True)] == [False] * 5 + [True, False] + [True] * 3 + [False] * 3 + [True]
    equal = {name: engine.rows.pop(name) for name in ("mul", "neg", "mul_2")}
    wide = engine.rows.pop(adds[5])
    assert wide["departure"] == goldens.WIDE and wide["input_cast"] == "bfloat16" and not wide["approved_departure"]
    assert wide["words_changed"] == int((actual[6].bfloat16() != exported[6].bfloat16()).sum()) > 0
    assert torch.equal(actual[6], actual[0].float())
    for name, index, basis in (("sub", 10, goldens.SUBTRACTED), ("sub_1", 11, goldens.WIDE),
                               ("sub_2", 12, goldens.SUBTRACTED)):
        row = engine.rows.pop(name)
        assert row["program"] == "sub" and row["departure"] == basis and not row["approved_departure"]
        changed = int((actual[index].bfloat16() != exported[index].bfloat16()).sum())
        assert row["words_changed"] == changed > 0 and row["relative_rms_error"] < .01
    assert list(engine.rows) == [*adds[:4], "mul_1"]
    for row, a, b in zip(engine.rows.values(), actual, exported):
        assert not row["approved_departure"] and row["largest_bf16_steps"] == 1
        assert row["words_changed"] == int((a != b).sum()) and row["words"] == 2048
    assert all(row["departure"] == goldens.EQUAL and row["program"] == "mul" and not row["words_changed"]
               for row in equal.values())
    for a, b in zip(goldens.replay(hw, graph, depart=False).run(*args), exported, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize('last,edge,covered', [
    (99, 1., True), (100, 1., False), (-1, 1., False), (99, 1.5, False), (99, 0., False), (99, -.5, False)])
def test_a_timestep_is_a_live_integer_step_times_fixed_frequencies(last, edge, covered):
    class Forms(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('fixed', torch.tensor([[edge, *torch.linspace(.1, 1, 39)]]))

        def forward(self, steps, live):
            column, fixed = steps[:, None], self.fixed.clone()
            angles = [column * fixed, fixed * column, column * live, column.float() * fixed, column * fixed,
                      torch.arange(5)[:, None] * fixed, column * fixed[:, :1], column * 2,
                      steps * fixed[0, :5], (steps + 1)[:, None] * fixed]
            return *(a.sin() for a in angles), angles[1].cos(), angles[4] + 1

    model, args = Forms(), (torch.tensor([0, 1, 50, 97, last]), torch.rand(1, 40))
    graph = torch.export.export(model, args).module()
    products = [n for n in graph.graph.nodes if n.target == torch.ops.aten.mul.Tensor]
    assert len(products) == 10
    assert [str(goldens.timestep(n)) for n in products] == ['steps', 'steps'] + ['None'] * 8
    engine = goldens.replay(goldens.hardware(), graph)
    engine.garbage_collect_values = False
    actual, exported = engine.run(*args), model(*args)
    # The run accepts the steps that keep each angle in the measured range.
    assert goldens.last_steps(engine.env) == {'steps': 66 if edge > 1 else 99}
    taken = {name: row for name, row in engine.rows.items() if row['departure'].startswith(goldens.STEP)}
    assert taken.keys() == {'mul', 'mul_1', 'sin', 'sin_1', 'cos'}
    # Only a fixture whose steps and frequencies all lie in the measured range is approved.
    for name, row in taken.items():
        assert row['approved_departure'] is covered and (goldens.RULE in row['departure']) is not covered
        assert ('approved for steps 0 to 99 and frequencies above 0 and at most 1, the range that was '
                'measured') in row['departure']
    # The rounding of the angle counts as well.
    for name, index in (('sin', 0), ('sin_1', 1), ('cos', 10)):
        assert taken[name]['largest_difference'] == float((actual[index] - exported[index]).abs().max()) > 0
    replayed = goldens.replay(goldens.hardware(), graph, depart=False).run(*args)
    assert all(torch.equal(a, b) for a, b in zip(replayed, exported, strict=True))
    assert not any(row['approved_departure'] for name, row in engine.rows.items() if name not in taken)
    assert not engine.rows.keys() & {f'sin_{n}' for n in range(2, 10)}


@pytest.mark.parametrize('fixed', [(.5, math.inf), (.5, math.nan), (math.inf, math.nan)])
def test_a_timestep_measures_its_finite_pairs(fixed):
    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('fixed', torch.tensor([fixed]))

        def forward(self, steps):
            angles = steps[:, None] * self.fixed
            return angles.sin(), angles.cos()

    steps = torch.tensor([99])
    engine = goldens.replay(goldens.hardware(), torch.export.export(Embedding(), (steps,)).module())
    for name, value, exported in zip(('sin', 'cos'), engine.run(steps), Embedding()(steps), strict=True):
        row = engine.rows[name]
        gap = (value - exported)[0, 0].abs().item()
        assert row['largest_difference'] == (gap if math.isfinite(fixed[0]) else None)
        assert not row['approved_departure'] and json.dumps(row, allow_nan=False)


def test_sine_and_cosine_goldens_are_the_words_of_penguin():
    rows = RowPrograms(load_design(os.environ['MERLIN_OOT_DESIGN']))
    words = torch.arange(1 << 16).to(torch.uint16).view(torch.bfloat16).reshape(-1, 32)
    for name in ('sin', 'cos'):
        golden = goldens._row(getattr(torch.ops.aten, name).default, (words,), {}).view(torch.uint16)
        assert golden.numpy().tobytes() == rows.evaluate(name, words.view(torch.uint16).numpy()).tobytes()
        # Penguin's tables fail from an angle of 512 on. From 65536 on, atlas-torchao's Python differs from them too.
        assert not torch.allclose(golden[0x4780 // 32].view(torch.bfloat16).float(),
                                  getattr(words[0x4780 // 32].float(), name)(), atol=0.1)


def test_an_additive_mask_equals_the_reference_on_every_score():
    from atlas_mlir.torchao import activate
    from atlas_mlir_native.vector_capture import bias_bf16

    activate()
    words = torch.arange(1 << 16).to(torch.uint16).view(torch.bfloat16).reshape(-1, 32)
    for value in (0., -0., -math.inf):
        mask = torch.full_like(words, value)
        exact = words.float() + mask
        # An infinite score of the other sign and a NaN score give a NaN, which Atlas writes as 0x7fc0.
        expected = exact.bfloat16().view(torch.uint16).int().masked_fill(exact.isnan(), 0x7fc0)
        for result in (goldens._row(torch.ops.aten.add.Tensor, (words, mask), {}), bias_bf16(words, mask)):
            assert torch.equal(result.view(torch.uint16).int(), expected)


def test_an_fp32_operand_is_rounded_also_for_a_bf16_result():
    class Scale(torch.nn.Module):
        def forward(self, x, scale):
            return x * scale

    args = torch.randn(4, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3)), torch.tensor(1.702)
    engine = goldens.replay(goldens.hardware(), torch.export.export(Scale(), args).module())
    actual = engine.run(*args)
    assert actual.dtype == torch.bfloat16 and torch.equal(actual, args[0] * args[1].bfloat16())
    row = engine.rows["mul"]
    assert row["departure"] == goldens.WIDE and row["input_cast"] == "bfloat16" and row["words_changed"] > 0


def test_a_difference_truncates_the_same_way_in_capture_and_goldens():
    from atlas_mlir.torchao import activate
    from atlas_mlir_native.vector_capture import sub_bf16

    activate()
    words = torch.arange(1 << 16).to(torch.uint16).view(torch.bfloat16).reshape(-1, 32)
    for other in (words.flip(0), words.roll(1, 1), -words, torch.full_like(words, 1.5), torch.full_like(words, math.inf)):
        golden = goldens._row(torch.ops.aten.sub.Tensor, (words, other), {})
        assert torch.equal(golden.view(torch.uint16).int(), sub_bf16(words, other).view(torch.uint16).int())


def test_a_row_shows_a_finite_value_that_atlas_makes_infinite():
    class Masked(torch.nn.Module):
        def forward(self, scores, mask):
            return torch.softmax(scores + mask, -1)

    mask = torch.zeros(3, 8)
    mask[0], mask[1, 5:] = torch.finfo(torch.float32).min, torch.finfo(torch.float32).min  # one row has no other score
    args = torch.arange(24.).reshape(3, 8) / 8, mask
    graph = torch.export.export(Masked(), args).module()
    engine = goldens.replay(goldens.hardware(), graph)
    actual, exported = engine.run(*args), Masked()(*args)
    assert exported.isfinite().all() and actual[0].isnan().all() and actual[1:].isfinite().all()
    # BF16 has no word for the mask's value, so all 11 masked sums become minus infinity here and not in FX.
    row = engine.rows["add"]
    assert (row["words"], row["words_changed"], row["finiteness_changed"]) == (24, 11, 11)
    assert goldens.difference(mask, mask)["words_changed"] == 0


def test_a_product_gives_the_atlas_nan():
    from atlas_mlir_native.vector_capture import mul_bf16

    x = torch.tensor([[0x7f80, 0xffff, 0x7f81, 0x8000]], dtype=torch.uint16).view(torch.bfloat16)
    y = torch.tensor([[0., 1., 1., 1.]], dtype=torch.bfloat16)
    golden = goldens._row(torch.ops.aten.mul.Tensor, (x, y), {})
    for value in (golden, mul_bf16(x, y)):
        assert value.view(torch.uint16).tolist() == [[0x7fc0, 0x7fc0, 0x7fc0, 0x8000]]


def test_difference_counts_words_and_steps():
    old = torch.tensor([1., 0., -0., float('nan'), 0.0078125], dtype=torch.bfloat16)
    new = torch.tensor([1.0234375, -0., -0., 1., -0.0078125], dtype=torch.bfloat16)
    report = goldens.difference(old[:4], new[:4])
    assert report == {'words': 4, 'words_changed': 3, 'largest_bf16_steps': 3, 'mean_bf16_steps': 1.,
                      'finiteness_changed': 1, 'relative_rms_error': 3 / 131}
    assert goldens.difference(old, new)['largest_bf16_steps'] == 2 * 0x3c00


def test_native_fixtures_and_short_cancellation(tmp_path, monkeypatch):
    hw = goldens.hardware()
    # The reset panel from test_quantized_sections. The old variant misses by one word.
    a = torch.tensor([[0x50, 0xd0, 0x09, 0x88] + [0] * 28], dtype=torch.uint8)
    b = torch.tensor([[0x50, 0x50, 0x09, 0x0a] + [0] * 28], dtype=torch.uint8)
    assert hw.accumulate(a, b, 'mxu1', compile=False, ipt_variant='model47').item() == 0x3681

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight', b.repeat(2, 1))
            self.register_buffer('exponent', torch.tensor([[0], [-1]], dtype=torch.int32))
            self.register_buffer('bias', torch.tensor([0, 0.1875], dtype=torch.bfloat16))

        def forward(self, x):
            result = torch.ops.atlas.qlinear.default(
                x, self.exponent[0], self.weight, self.exponent, self.bias, 'bfloat16', 'atlas_e4m3')
            return torch.relu(result)

    model = torch.nn.Sequential(Linear())
    second = a.clone()
    second[:, 1:] = 0
    tensors = export(tmp_path, model, (a, second), {'0': {}})

    def save():
        save_file(tensors, tmp_path / 'fixtures.safetensors')
        seal_files(tmp_path)

    out = tmp_path / 'results'
    seal = goldens.produce(tmp_path, out)
    assert seal == json.loads((out / 'seal.json').read_text())
    assert seal['goldens_sha256'] == goldens.digest(out / 'goldens.safetensors')
    assert seal['ipt_variant'] == 'numba' and seal['units'] == {'0': 'mxu1'}
    assert [row['relu_clamps'] for row in seal['cases']] == [1, 1]
    result = load_file(out / 'goldens.safetensors')
    assert result['case_0.output_0'].view(torch.int16)[0, 0] == 0x3680
    assert result['case_1.output_0'].tolist() == [[64., 32.]]
    assert tensors['case_1.output_0'][0, 1] == 32.25  # RNE bias differs

    tensors['case_1.output_0'].view(torch.uint8)[0, 0] ^= 1
    save()
    # The refusal names the output, the processor where it is known, and the setting where it may help.
    monkeypatch.setattr(goldens, 'CPUINFO', tmp_path / 'cpuinfo', raising=False)
    for flags, isa, end in ((None, '', 'case_1.output_0'), ('avx512_vnni', '', 'case_1.output_0 on Test CPU'),
                            ('avx512_vnni avx512_bf16', '', 'AVX512_CORE_VNNI may help, for this deploy alone'),
                            ('avx512_vnni avx512_bf16', 'AVX2', 'on Test CPU with ONEDNN_MAX_CPU_ISA=AVX2')):
        if flags:
            goldens.CPUINFO.write_text(f'processor : 0\nmodel name\t: Test CPU\nflags : fpu {flags}\n\nmodel name\t: Other\n')
        monkeypatch.setenv('ONEDNN_MAX_CPU_ISA', isa)
        with pytest.raises(ValueError, match=r'unchanged graph differs from case_1\.output_0') as refused:
            goldens.produce(tmp_path, tmp_path / 'bad')
        assert str(refused.value).endswith(end)
    monkeypatch.delenv('ONEDNN_MAX_CPU_ISA', raising=False)
    (tmp_path / 'parity.json').write_text('{}')
    with pytest.raises(ValueError, match='parity.json differs'):
        goldens.produce(tmp_path, tmp_path / 'bad')


def seal_files(fx):
    files = {k: {'sha256': goldens.digest(fx / k)}
             for k in ('model.pt2', 'parity.json', 'fixtures.safetensors', 'policy.json')}
    (fx / 'fx_manifest.json').write_text(json.dumps({'native_fp8': True, 'files': files}))


def export(fx, model, inputs, sites, allowed=None):
    """Save a native FX bundle whose policy authorizes the given units."""
    fx.mkdir(exist_ok=True)
    torch.export.save(torch.export.export(model, inputs[:1]), fx / 'model.pt2')
    cases, tensors = [], {}
    for index, x in enumerate(inputs):
        src, dst = f'case_{index}.input_0', f'case_{index}.output_0'
        cases.append({'inputs': [src], 'outputs': [dst]})
        tensors[src], tensors[dst] = x.clone(), model(x)
    accumulate = {'mxu': 'ipt'} | ({} if allowed is None else {'allowed_mxu': allowed})
    (fx / 'parity.json').write_text(json.dumps({'cases': cases}))
    (fx / 'policy.json').write_text(json.dumps({'accumulate': accumulate, 'sites': sites}))
    save_file(tensors, fx / 'fixtures.safetensors')
    seal_files(fx)
    return tensors


def test_a_written_input_starts_every_replay_unchanged(tmp_path, monkeypatch):
    class Written(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('codes', torch.zeros(1, 32, dtype=torch.uint8))
            self.register_buffer('exponent', torch.zeros(32, 1, dtype=torch.int32))

        def forward(self, x):
            zero = torch.ops.atlas.qlinear.default(self.codes, self.exponent[0], self.codes.expand(32, 32),
                                                   self.exponent, None, 'bfloat16', 'atlas_e4m3')
            return torch.nn.functional.silu(x.add_(zero), inplace=True)

    goldens.hardware()  # registers the operators
    x = torch.linspace(-4, 4, 32)[None].bfloat16()
    golden = goldens._row(torch.ops.aten.silu.default, (x.clone(),), {})
    tensors = export(tmp_path / 'fx', torch.nn.Sequential(Written()), (x.clone(),), {'0': {}})
    case, = goldens.produce(tmp_path / 'fx', tmp_path / 'out')['cases']
    assert torch.equal(load_file(tmp_path / 'out/goldens.safetensors')['case_0.output_0'], golden)
    assert case['inputs'] == {'case_0.input_0': goldens.tensor_digest(x)}
    exported = {'case_0.output_0': goldens.tensor_digest(tensors['case_0.output_0'])}
    assert case['outputs_with_exported_rounding'] == exported != case['outputs']
    # The seal is strict JSON.
    monkeypatch.setattr(goldens, 'difference', lambda *_: {'relative_rms_error': math.nan})
    with pytest.raises(ValueError, match='not JSON compliant'):
        goldens.produce(tmp_path / 'fx', tmp_path / 'nan')


def test_an_export_without_a_departure_has_no_third_replay(tmp_path):
    class Counted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('codes', torch.zeros(1, 32, dtype=torch.uint8))
            self.register_buffer('exponent', torch.zeros(1, 1, dtype=torch.int32))
            self.register_buffer('counter', torch.zeros(1, dtype=torch.int64))

        def forward(self, x):
            self.counter.add_(x)
            zero = torch.ops.atlas.qlinear.default(self.codes, self.exponent[0], self.codes, self.exponent, None,
                                                   'bfloat16', 'atlas_e4m3')
            return zero.masked_fill(self.counter == 5, 1)

    goldens.hardware()  # registers the operators
    export(tmp_path / 'fx', torch.nn.Sequential(Counted()), (torch.tensor([1]), torch.tensor([2])), {'0': {}})
    # Two replays leave the counter at 2, and the second case reads 4. A third replay would make it 5.
    for case in goldens.produce(tmp_path / 'fx', tmp_path / 'out')['cases']:
        assert not case['bf16_vpu_rows'] and case['outputs_with_exported_rounding'] == case['outputs']


def test_each_site_replays_on_its_authorized_unit(tmp_path):
    hw = goldens.hardware()
    rng = torch.Generator().manual_seed(64)
    codes = torch.tensor([0x50, 0xd0, 0x09, 0x88, 0x38, 0xb9, 0x41, 0x22, 0x7e, 0xc6], dtype=torch.uint8)
    x = codes[torch.randint(len(codes), (4, 64), generator=rng)]

    class Site(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('weight_codes', codes[torch.randint(len(codes), (8, 64), generator=rng)])
            self.register_buffer('weight_scale_exp', torch.zeros((8, 1), dtype=torch.int32))
            self.register_buffer('input_scale_exp', torch.zeros(1, dtype=torch.int32))

        def forward(self, x):
            return torch.ops.atlas.qlinear.default(x, self.input_scale_exp, self.weight_codes,
                                                   self.weight_scale_exp, None, 'bfloat16', 'atlas_e4m3')

    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = Site(), Site()

        def forward(self, x):
            return self.a(x) + self.b(x)

    model = Pair()
    graph = torch.export.export(model, (x,)).module()
    words = {unit: goldens.replay(hw, graph, {n.name: (None, unit) for n in graph.graph.nodes}).run(x)
             for unit in goldens.UNITS}
    alone = {(site, unit): hw.Replay(torch.export.export(getattr(model, site), (x,)).module(),
                                     unit=unit, compile=False).run(x)
             for site in 'ab' for unit in goldens.UNITS}
    mixed = hw.vadd_trunc(*(alone[site].view(torch.uint16).int() for site in (('a', 'mxu0'), ('b', 'mxu1'))))
    mixed = mixed.short().view(torch.bfloat16)
    assert len({value.view(torch.int16).numpy().tobytes() for value in (*words.values(), mixed)}) == 3
    sites = {name: {'weight': {'codes': f'{name}.weight_codes'}} for name in 'ab'}

    def produce(name, allowed, narrowed=None, selected=None):
        fx = tmp_path / name
        export(fx, model, (x,), {k: v | (narrowed or {}).get(k, {}) for k, v in sites.items()}, allowed)
        seal = goldens.produce(fx, fx / 'out', selected)
        return seal['units'], load_file(fx / 'out/goldens.safetensors')['case_0.output_0']

    def same(actual, expected):
        return torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    # Without allowed_mxu the export assumes MXU1. The ipt label alone never selects a unit.
    units, value = produce('absent', None)
    assert units == {'a': 'mxu1', 'b': 'mxu1'} and same(value, words['mxu1'])
    units, value = produce('ipt-mxu0', ['mxu0'])
    assert units == {'a': 'mxu0', 'b': 'mxu0'} and same(value, words['mxu0'])
    narrowed = {k: {'allowed_mxu': ['mxu0']} for k in 'ab'}
    units, value = produce('narrower', ['mxu1', 'mxu0'], narrowed)
    assert units == {'a': 'mxu0', 'b': 'mxu0'} and same(value, words['mxu0'])
    narrowed = {'a': {'allowed_mxu': ['mxu0']}, 'b': {'allowed_mxu': ['mxu1']}}
    units, value = produce('mixed', ['mxu0', 'mxu1'], narrowed)
    assert units == {'a': 'mxu0', 'b': 'mxu1'} and same(value, mixed)

    with pytest.raises(ValueError, match='a: mxu1 is not authorized'):
        produce('reassigned', ['mxu0'], selected={'a': 'mxu1'})
    with pytest.raises(ValueError, match='b: mxu0 is not authorized'):
        produce('reassigned-site', ['mxu0', 'mxu1'], narrowed, {'b': 'mxu0'})
    with pytest.raises(ValueError, match='a: allowed_mxu widens the export'):
        produce('widened', ['mxu0'], {'a': {'allowed_mxu': ['mxu0', 'mxu1']}})

    # Both units are allowed, so the selection is frozen into the seal and changes output words.
    with pytest.raises(ValueError, match=r"a: select one of \['mxu0', 'mxu1'\]"):
        produce('ambiguous', ['mxu0', 'mxu1'])
    first = produce('first', ['mxu0', 'mxu1'], selected={'a': 'mxu0', 'b': 'mxu0'})
    second = produce('second', ['mxu0', 'mxu1'], selected={'a': 'mxu1', 'b': 'mxu1'})
    assert first[0] == {'a': 'mxu0', 'b': 'mxu0'} and second[0] == {'a': 'mxu1', 'b': 'mxu1'}
    assert same(first[1], words['mxu0']) and same(second[1], words['mxu1']) and not same(first[1], second[1])

    with pytest.raises(ValueError, match='does not read the weight codes of site a'):
        produce('wrong-site', ['mxu0'], {'a': {'weight': {'codes': 'b.weight_codes'}}})


@pytest.mark.parametrize("width", [1, 24, 32, 64, 227, 1025])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_softmax_preserves_head_boundaries_and_reduction_order(width, dtype):
    rows = RowPrograms(load_design(os.environ['MERLIN_OOT_DESIGN']))
    x = torch.randn((2, 3, 4, width), generator=torch.Generator().manual_seed(81)).to(dtype)
    x[:, 0, 0] = -torch.inf
    x[:, 1, 1, ::2] = -torch.inf
    x[:, 2, 2, 0] = torch.nan
    raw = x.view(torch.uint16) if dtype == torch.bfloat16 else x
    expected = torch.from_numpy(rows.evaluate("softmax", raw.numpy()))
    aten = torch.ops.aten
    for target, args in [(aten.softmax.int, (x, 3)), (aten._softmax.default, (x, -1, False))]:
        result = goldens._row(target, args, {})
        assert result.shape == x.shape and result.dtype == dtype
        assert torch.equal(result.view(torch.uint8), expected.view(torch.bfloat16).to(dtype).view(torch.uint8))
    with pytest.raises(ValueError, match="last-axis softmax"):
        goldens._row(aten.softmax.int, (x, 1), {})
    with pytest.raises(ValueError, match="last-axis softmax"):
        goldens._row(aten._softmax.default, (x, -1, True), {})


@pytest.mark.parametrize('unit', goldens.UNITS)
def test_compiled_tiles_give_the_words_of_the_eager_reference(unit):
    hw = goldens.hardware()
    a, b = (torch.randint(0, 256, (rows, 70), dtype=torch.uint8, generator=torch.Generator().manual_seed(rows))
            for rows in (33, 47))
    eager, compiled = (hw.accumulate(a, b, unit, compile=form, ipt_variant=goldens.VARIANT) for form in (False, True))
    assert torch.equal(eager, compiled) and len(eager.unique()) > 100


@pytest.mark.parametrize(('rows', 'compiler', 'compiled'), [
    (1 << 11, 'c++', False), ((1 << 11) + 32, 'c++', True), ((1 << 11) + 32, None, False)])
def test_only_a_large_graph_on_a_host_with_a_compiler_compiles_its_tiles(rows, compiler, compiled, monkeypatch):
    class Site(torch.nn.Module):
        def forward(self, x, scale, weight, exponent):
            return torch.ops.atlas.qlinear.default(x, scale, weight, exponent, None, 'bfloat16', 'atlas_e4m3')

    hw = goldens.hardware()  # registers the call of the site
    monkeypatch.setattr(goldens.shutil, 'which', {goldens.inductor.cpp.cxx[1]: compiler}.get)
    codes = [torch.zeros(size, dtype=torch.uint8).view(torch.float8_e4m3fn) for size in ((rows, 512), (256, 512))]
    exponents = [torch.zeros((), dtype=torch.int32)] * 2
    graph = torch.export.export(Site(), (codes[0], exponents[0], codes[1], exponents[1])).module()
    assert goldens.replay(hw, graph).compile is compiled


def test_timestep_identity_views():
    class Angles(torch.nn.Module):
        def forward(self, steps):
            frequencies = torch.exp(torch.arange(32) * -0.1)

            def table(x):
                return (x[:, None] * frequencies).sin()

            return (table(steps[:5].repeat_interleave(1)), table(steps[:4]),
                    table(steps.repeat_interleave(2)), table((steps + 1).repeat_interleave(1)))

    args = (torch.tensor([99, 80, 60, 40, 20]),)
    graph = torch.export.export(Angles(), args).module()
    products = [n.args[0] for n in graph.graph.nodes if n.target == torch.ops.aten.sin.default]
    assert [str(goldens.timestep(n)) for n in products] == ['steps', 'None', 'None', 'None']
    engine = goldens.replay(goldens.hardware(), graph)
    engine.garbage_collect_values = False
    engine.run(*args)
    assert goldens.last_steps(engine.env) == {'steps': 99}


@pytest.mark.parametrize('repeat', [False, True])
def test_timestep_with_data_dependent_extent_is_not_an_identity(repeat):
    class Angles(torch.nn.Module):
        def forward(self, steps, mask):
            count = mask.nonzero().shape[0]
            if repeat:
                selected = torch.ops.aten.repeat_interleave.self_int(steps, count, dim=0)
            else:
                selected = torch.ops.aten.slice.Tensor(steps, 0, 0, count)
            return (selected[:, None] * torch.arange(2).float()).sin()

    args = (torch.arange(6), torch.tensor([True, False, True, True, False, False]))
    graph = torch.export.export(Angles(), args, strict=False).module()
    assert graph(*args).shape == (18 if repeat else 3, 2)
    product, = [n.args[0] for n in graph.graph.nodes if n.target == torch.ops.aten.sin.default]
    assert goldens.timestep(product) is None
