"""Bounded group selection, ordered continuation, and failure classification."""

from dataclasses import asdict, replace

import pytest

from atlas_mlir_native import authored_application as application
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.tile_groups import GroupReuseUnavailable, candidates, segments

GEOMETRY = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)


@pytest.mark.parametrize("n,k,groups", [(35, 65, 2), (100, 65, 4), (128, 2048, 4),
                                       (65, 65, 1), (32, 2051, 1), (64, 2048, 1)])
def test_bounded_selection_preserves_work_and_reduces_transfer_cost(n, k, groups):
    choices = candidates(GEOMETRY, n, k)
    assert choices[0].groups == groups
    baseline = choices[-1]
    assert baseline.groups == 1
    for plan in choices:
        assert sum(p for p, _ in plan.segments) == (k + 31) // 32
        assert [s for _, s in plan.segments] == [False] + [True] * (len(plan.segments) - 1)
        assert plan.launches <= baseline.launches
        for p, seeded in plan.segments:
            assert (plan.groups + 1) * p + plan.groups * seeded <= GEOMETRY.input_slots
        if plan.groups > 1:
            assert plan.read_bytes + plan.write_bytes < baseline.read_bytes + baseline.write_bytes
            assert ((n + 31) // 32) % plan.groups == 0
    assert candidates(GEOMETRY, n, k, enabled=False) == (baseline,)


@pytest.mark.parametrize("slots", [6, 10, 16, 64, 128])
def test_narrower_windows_retain_legal_seeded_fallback(slots):
    geometry = replace(GEOMETRY, input_slots=slots)
    for plan in candidates(geometry, 128, 2051):
        assert sum(p for p, _ in plan.segments) == 65
        assert all((plan.groups + 1) * p + plan.groups * s <= slots for p, s in plan.segments)


@pytest.mark.parametrize('n,k', [(256, 2048), (249, 2051), (5632, 2048)])
def test_eight_output_opt_in_reduces_dispatches_without_extra_traffic(n, k):
    default, wide = (candidates(GEOMETRY, n, k, max_groups=limit)[0] for limit in (4, 8))
    assert default.groups == 4 and wide.groups == 8
    assert wide.launches < default.launches
    assert wide.read_bytes + wide.write_bytes <= default.read_bytes + default.write_bytes
    assert sum(p for p, _ in wide.segments) == (k + 31) // 32
    assert all(9 * p + 8 * seeded <= GEOMETRY.input_slots for p, seeded in wide.segments)


def test_packed_fp8_counts_window_bytes_and_eliminates_k_continuations():
    options = dict(max_groups=8, uniform_continuations=True, packed_inputs=True)
    plan = candidates(GEOMETRY, 2048, 2048, **options)[0]
    assert plan.groups == 8 and plan.segments == ((16, False), (24, True), (24, True))
    assert plan.launches == 24
    small = replace(GEOMETRY, input_slots=16)
    for p, seeded in segments(small, 2048, 8, packed_inputs=True):
        assert 9 * p * 1024 + 8 * int(seeded) * 2048 <= 16 * 2048
    assert candidates(GEOMETRY, 32, 2048, **options)[0] == candidates(GEOMETRY, 32, 2048)[0]


def test_extended_continuations_require_a_launch_saving_and_keep_same_width_fallback(monkeypatch, tmp_path):
    options = dict(max_groups=8, packed_inputs=True, uniform_continuations=True)
    regular = candidates(GEOMETRY, 2048, 5632, **options)[0]
    plans = candidates(GEOMETRY, 2048, 5632, **options, extended_continuations=True)
    assert plans[0].groups == 8 and regular in plans
    assert plans[0].segments == ((20, False),) + ((26, True),) * 6
    assert regular.launches - plans[0].launches == 8
    assert candidates(GEOMETRY, 2048, 2048, **options, extended_continuations=True)[0] == candidates(
        GEOMETRY, 2048, 2048, **options)[0]
    def compile_group(design, geometry, parts, out, trial, *, groups, **kwargs):
        if any(p > 24 for p, _ in parts):
            raise GroupReuseUnavailable("insufficient registers")
        return [0]
    monkeypatch.setattr(application, "_tiles", compile_group)
    actual, _ = application._select_tiles(None, GEOMETRY, 2048, 5632, tmp_path, {}, onchip=False,
                                          cache={}, enabled=True, extended_continuations=True, **options)
    assert actual == regular


def test_wider_opt_in_preserves_cheaper_four_output_down_projection():
    assert candidates(GEOMETRY, 2048, 5632, max_groups=8)[0].groups == 4
    assert candidates(GEOMETRY, 100, 2048, max_groups=8)[0].groups == 4
    assert candidates(GEOMETRY, 256, 2048, enabled=False, max_groups=8)[0].groups == 1


def test_reuse_refusal_discards_trial_images_and_retries_smaller_groups(monkeypatch, tmp_path):
    attempted, tiles = [], {}

    def compile_group(*args, groups, **kwargs):
        trial = args[4]
        attempted.append(groups)
        trial[(1, False, groups)] = (0, b"image", None)
        if groups > 1:
            raise GroupReuseUnavailable("register pressure")
        return [0]

    monkeypatch.setattr(application, "_tiles", compile_group)
    plan, selected = application._select_tiles(None, GEOMETRY, 128, 65, tmp_path, tiles,
                                              onchip=False, cache={}, enabled=True)
    assert attempted == [4, 2, 1]
    assert plan.groups == 1 and selected == [0]
    assert list(tiles) == [(1, False, 1)]


def test_compilation_errors_and_work_exhaustion_are_not_fallbacks(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("allocation work budget exhausted")

    monkeypatch.setattr(application, "_tiles", fail)
    with pytest.raises(RuntimeError, match="work budget exhausted"):
        application._select_tiles(None, GEOMETRY, 128, 65, tmp_path, {},
                                  onchip=False, cache={}, enabled=True)


def test_grouped_abi_authenticates_each_output_and_seed():
    g, panels = 4, 2
    inputs = [dict(index=i, address=GEOMETRY.input_base + i * 2048,
                   bytes=1024, dtype="fp8_e4m3fn", layout="row_major") for i in range(10)]
    inputs += [dict(index=i, address=GEOMETRY.input_base + i * 2048,
                    bytes=2048, dtype="bf16", layout="bf16_column_halves") for i in range(10, 14)]
    outputs = [dict(index=i, address=GEOMETRY.input_base + (14 + i) * 2048,
                    bytes=2048, dtype="bf16", layout="bf16_column_halves") for i in range(4)]
    abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(GEOMETRY),
               inputs=inputs, outputs=outputs)
    assert application._tile_ports(abi, GEOMETRY, panels, True, g) == (inputs, outputs)
    for bad in ({**abi, "outputs": list(reversed(outputs))},
                {**abi, "inputs": inputs[:-1]},
                {**abi, "outputs": outputs[:-1]}):
        with pytest.raises(ValueError, match="ordered operand or continuation ABI"):
            application._tile_ports(bad, GEOMETRY, panels, True, g)

    # Both activation slots carry the live extent. Weights and seeds stay full.
    short = [{**port, "bytes": 32, "zero_padded_rows": 31} if i < panels else port
             for i, port in enumerate(inputs)]
    specialized = {**abi, "inputs": short}
    assert application._tile_ports(specialized, GEOMETRY, panels, True, g, 1) == (short, outputs)
    with pytest.raises(ValueError, match="ordered operand or continuation ABI"):
        application._tile_ports(specialized, GEOMETRY, panels, True, g, 1, compact_results=True)
    with pytest.raises(ValueError, match="differs from the selected activation prefix"):
        application._tile_ports(specialized, GEOMETRY, panels, True, g)
    for i, override in [(1, {"zero_padded_rows": 30}), (panels, {"zero_padded_rows": 31}),
                        (len(short) - 1, {"zero_padded_rows": 31}), (0, {"bytes": 1024})]:
        altered = short.copy()
        altered[i] = {**short[i], **override}
        with pytest.raises(ValueError):
            application._tile_ports({**abi, "inputs": altered}, GEOMETRY, panels, True, g, 1)


@pytest.mark.parametrize("groups,k,expected", [
    (4, 2048, [16, 24, 24]), (4, 5632, [8] + [24] * 7),
    (8, 2048, [12] + [13] * 4), (8, 2051, [13] * 5),
    (8, 449, [14, 1]), (8, 443, [14]),
])
def test_uniform_continuations_keep_launches_and_dma(groups, k, expected):
    greedy = candidates(GEOMETRY, 256, k, max_groups=groups)
    uniform = candidates(GEOMETRY, 256, k, max_groups=groups, uniform_continuations=True)
    for a, b in zip(greedy, uniform, strict=True):
        assert (a.groups, a.launches, a.read_bytes, a.write_bytes) == (b.groups, b.launches, b.read_bytes, b.write_bytes)
        assert sum(p for p, _ in b.segments) == (k + 31) // 32
        assert all(seeded == bool(i) for i, (_, seeded) in enumerate(b.segments))
    assert [p for p, _ in segments(GEOMETRY, k, groups, uniform_continuations=True)] == expected


def test_compact_dispatch_priority_only_reorders_admitted_partial_groups(monkeypatch, tmp_path):
    def accept(*args, **kwargs):
        return [0]

    monkeypatch.setattr(application, "_tiles", accept)
    def selected(rows, compact, priority):
        plan, _ = application._select_tiles(None, GEOMETRY, 2048, 5632, tmp_path, {}, onchip=False, cache={},
                                            enabled=True, max_groups=8, activation_rows=rows,
                                            compact_results=compact, compact_priority=priority)
        return plan
    traffic = selected(1, True, "traffic")
    dispatch = selected(1, True, "dispatches")
    assert (traffic.groups, dispatch.groups) == (4, 8)
    assert dispatch.launches < traffic.launches
    assert selected(None, True, "dispatches") == selected(None, True, "traffic")
    assert selected(1, False, "dispatches") == selected(1, False, "traffic")


def test_compact_results_price_packed_outputs_and_short_seeds():
    before = candidates(GEOMETRY, 2048, 2048, max_groups=8, activation_rows=1)[0]
    after = candidates(GEOMETRY, 2048, 2048, max_groups=8, activation_rows=1, compact_results=True)[0]
    tiles = 2048 // GEOMETRY.tile_n
    assert after.groups == before.groups == 4
    assert before.launches == after.launches
    assert before.write_bytes - after.write_bytes == tiles * len(after.segments) * (2048 - 64)
    assert before.read_bytes - after.read_bytes == tiles * (len(after.segments) - 1) * (2048 - 1056)
    assert candidates(GEOMETRY, 32, 2048, activation_rows=1, compact_results=True) == candidates(GEOMETRY, 32, 2048)
    assert candidates(GEOMETRY, 256, 2048, compact_results=True) == candidates(GEOMETRY, 256, 2048)


def test_partial_activation_cost_selects_decode_group_and_preserves_full_slots():
    greedy = candidates(GEOMETRY, 2048, 2048, max_groups=8)[0]
    decode = candidates(GEOMETRY, 2048, 2048, max_groups=8, activation_rows=1)[0]
    assert (greedy.groups, decode.groups) == (8, 4)
    batches = 2048 // (32 * decode.groups)
    assert decode.read_bytes == batches * (64 * (4 * 1024 + 32) + 2 * 4 * 2048)
    assert candidates(GEOMETRY, 32, 2048, activation_rows=1) == candidates(GEOMETRY, 32, 2048)


@pytest.mark.parametrize("n,k", [(5632, 2048), (2048, 5632), (65, 803), (249, 2051)])
def test_fixed_group_prefix_preserves_full_candidate_order(n, k):
    full = candidates(GEOMETRY, n, k, max_groups=8)
    fixed = candidates(GEOMETRY, n, k, max_groups=8, activation_rows=1, fixed_groups=True)
    for before, after in zip(full, fixed, strict=True):
        assert (before.groups, before.segments, before.launches, before.write_bytes) == (
            after.groups, after.segments, after.launches, after.write_bytes)
        batches = ((n + 31) // 32) // before.groups
        saved = batches * ((k + 31) // 32) * (1024 - 32) if before.groups > 1 else 0
        assert after.read_bytes == before.read_bytes - saved


@pytest.mark.parametrize("n,k,batch,copies", [(64, 64, 32, 4), (64, 64, 6, 2),
                                                (64, 64, 3, 1), (63, 64, 32, 1), (64, 2048, 32, 1)])
def test_attention_batch_admission_and_traffic(monkeypatch, tmp_path, n, k, batch, copies):
    monkeypatch.setattr(application, "_tiles", lambda *args, **kwargs: [0])
    options = dict(onchip=False, enabled=True, cache={}, max_groups=8, packed_inputs=True)
    separate, _ = application._select_tiles(None, GEOMETRY, n, k, tmp_path, {}, **options)
    grouped, _ = application._select_tiles(None, GEOMETRY, n, k, tmp_path, {}, attention_matrices=batch, **options)
    assert grouped.matrices == copies
    assert grouped.segments == separate.segments
    assert grouped.read_bytes == copies * separate.read_bytes
    assert grouped.write_bytes == copies * separate.write_bytes


@pytest.mark.parametrize("distinct", [False, True])
def test_compact_imem_requires_each_frame_inside_exact_host_shadow(distinct):
    from atlas_mlir.exactness.resident_schedule import resident_schedule

    record = dict(schema="atlas.imem_residency.v2", runtime="atlas_host_ensure_compact_image",
                  copy_words=7, host_shadow_bytes=28, slots=2, launches=2, images=["a", "b"],
                  starts=[[0, 2], [1, 5]], calls=[[0, ["first", "second"]]])
    if distinct:
        record.update(schema="atlas.imem_residency.v3", runtime="atlas_host_ensure_distinct_image", host_slot_bytes=48)
    deployment = dict(provider=dict(host_map=dict(imem_bytes=128), imem_residency=record,
                                    images=[dict(path="first", sha256="a", bytes=12), dict(path="second", sha256="b", bytes=8)],
                                    regions=[dict(context_index=0, launches_per_invocation=2)]))
    assert resident_schedule(deployment) == dict(starts=[("a", 2), ("b", 5)], imem_words=7)
    if distinct:
        record["starts"][1][1] = 4
        with pytest.raises(AssertionError, match="distinct IMEM slot"):
            resident_schedule(deployment)
        record["starts"][1][1] = 5
    for capacity in (6, 8, 33):
        record.update(copy_words=capacity, host_shadow_bytes=capacity * 4)
        with pytest.raises(AssertionError):
            resident_schedule(deployment)


def test_uniform_extended_lengths_share_the_seed_image_across_different_k():
    opts = dict(max_groups=8, uniform_continuations=True, packed_inputs=True)
    for k, reset in ((2048, 12), (5632, 20)):
        regular = candidates(GEOMETRY, 2048, k, extended_continuations=True, **opts)[0]
        options = candidates(GEOMETRY, 2048, k, uniform_extended=True, **opts)
        plan = options[0]
        assert plan.segments == ((reset, False),) + ((26, True),) * (len(regular.segments) - 1)
        assert regular in options
        assert (plan.launches, plan.read_bytes, plan.write_bytes) == (regular.launches, regular.read_bytes, regular.write_bytes)
    assert candidates(GEOMETRY, 64, 65, uniform_extended=True, **opts)[0] == candidates(GEOMETRY, 64, 65, **opts)[0]


def test_balanced_packed_slices_share_a_width_without_an_extra_launch():
    args = dict(packed_inputs=True, uniform_continuations=True)
    assert segments(GEOMETRY, 32 * 60, 4, **args) == ((12, False), (24, True), (24, True))
    assert segments(GEOMETRY, 32 * 60, 4, balanced=True, **args) == ((20, False), (20, True), (20, True))
    assert segments(GEOMETRY, 32 * 61, 4, balanced=True, **args) == segments(GEOMETRY, 32 * 61, 4, **args)
