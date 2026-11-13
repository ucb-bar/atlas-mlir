"""Compiler-owned two-dimensional operand reuse for MXU1 quantized loops.

The A-resident route keeps one activation K panel in FP8 registers and
streams every weight tile once per output row, so weight DRAM traffic grows
with the number of M tiles. This route keeps a block of ``rows`` complete
activation K panels in invocation-local VMEM slots and streams each weight
column panel once per block:

* A DRAM bytes: once (unchanged);
* W DRAM bytes: ``ceil(mc / rows)`` times instead of ``mc`` times.

Per (M block, output column) the weight column panel lives in FP8 registers.
Rows are processed in pairs: one ``mxu_load_weight`` per K tile feeds both
rows' accumulator chains. Each accumulator chain keeps the source K order and
the per-tile BF16 readout boundary; the registered pipeline may retain both
chains in the two physical MXU accumulator slots. Completed tiles are saved to
result slots, then one shared signed-exponent restoration loop publishes the
block's tiles. Only static slot addresses are used, so every VMEM access is
checked by the existing slot allocator, spill verifier and timing pipeline.
"""
from __future__ import annotations

from math import prod
import os

from .exponent_restoration import exponent_geometry

STATE = "!atlas.virtual_state"
FP8 = "!atlas.virtual_fp8"
BF16 = "!atlas.virtual_bf16"
SLOT = "!atlas.virtual_spill"

# Selected resources (AtlasVirtualAllocation.cpp): bank 2 holds eight 2 KiB DMA
# staging windows, then a 61440-word compiler spill frame. FP8 slots are one
# 256-word register image and BF16 slots are 512 words.
SPILL_FRAME_WORDS = 65536 - 8 * 512
# With the opt-in `atlas.dram_extended_spill_frame` marker the same frame
# continues through bank 3 and ends at the conservative 1 MiB bringup bound.
EXTENDED_SPILL_FRAME_WORDS = (1 << 20) // 4 - (131072 + 8 * 512)
FP8_SLOT_WORDS = 256
BF16_SLOT_WORDS = 512
# Nine fixed restoration scratch tiles plus explicit room for compiler spills.
RESTORATION_WORDS = 9 * BF16_SLOT_WORDS
SPILL_HEADROOM_WORDS = 8 * FP8_SLOT_WORDS
# One weight column chunk lives in FP8 registers beside two activation
# temporaries per row pair and lowering temporaries: 32 registers in total.
# Longer K is processed in source-order chunks of at most this many tiles.
W_CHUNK_TILES = 24
# Bound unrolled code size (64 KiB IMEM): tile products per column body, and
# the restoration dispatch chain. The default keeps every registered-pipeline
# atlas-opt invocation of the native route within its 30 s tool budget
# (measured: 192 products 22.5 s for the complete pipeline, 384 products
# 98 s). ATLAS_QLOOP_BLOCK_PRODUCTS may raise it to the IMEM-safe 384 for
# standalone registered-pipeline builds that have no per-tool timeout.
DEFAULT_BLOCK_PRODUCTS = 8 * 24
IMEM_BLOCK_PRODUCTS = 16 * 24
MAX_BLOCK_ROWS = 16


# Weight streaming (opt-in ATLAS_QLOOP_WEIGHT_STREAM=1). Lowering launches a
# virtual DMA load at its source position and defers the staging VLOAD (the
# DMA wait) to the tile's first use, or to a launch reusing its staging
# window, or to the block terminator. Scratch-slot save/restore are
# scheduling barriers, so the source order below is the issue order. The
# streamed schedule therefore places each weight load where it should launch:
# chunk j+1's loads are spread over chunk j's MXU steps, so the DMA engine
# keeps streaming while the MXU works on registers already loaded.
STREAM_CHUNK_TILES = 12
# Activation-block staging keeps this many loads launched ahead of their save
# (one per staging window), instead of waiting on each transfer in turn.
STAGING_LOOKAHEAD = 8


def weight_stream_enabled():
    value = os.environ.get('ATLAS_QLOOP_WEIGHT_STREAM', '')
    if value not in ('', '0', '1'):
        raise ValueError('ATLAS_QLOOP_WEIGHT_STREAM must be 0 or 1')
    return value == '1'


def stream_plan(rows, kc):
    """Issue plan for one (block, column) body of the streamed schedule.

    Returns ``(chunks, prologue, after)``: K chunks in source order, the weight
    tiles loaded before the first MXU step, and for each MXU step (chunk,
    pair, k in chunk-major order) the tiles loaded right after it.

    One row pair consumes each weight tile once, so a single chunk is
    streamed with a fixed lookahead. Several pairs reuse a chunk's tiles, so
    chunk j+1 is loaded, evenly spread, during chunk j's steps; partial sums
    cross chunk boundaries through the rows' BF16 result slots, the same
    per-tile readout boundary as the unstreamed schedule's long-K chunks.

    The plan is checked, not assumed: every tile is loaded exactly once, in
    K order, before its first use, and at most W_CHUNK_TILES weight registers
    are live at any point (the unstreamed schedule's register budget).
    """
    pairs = (rows + 1) // 2
    if pairs == 1:
        chunks = [range(0, kc)]
        lookahead = min(kc, STREAM_CHUNK_TILES)
        prologue = list(range(lookahead))
        after = [[k + lookahead] if k + lookahead < kc else [] for k in range(kc)]
    else:
        count = -(-kc // STREAM_CHUNK_TILES)
        bounds = [kc * j // count for j in range(count + 1)]
        chunks = [range(bounds[j], bounds[j + 1]) for j in range(count)]
        prologue = list(chunks[0])
        after = []
        for j, chunk in enumerate(chunks):
            steps = pairs * len(chunk)
            following = list(chunks[j + 1]) if j + 1 < len(chunks) else []
            slots = [[] for _ in range(steps)]
            for index, tile in enumerate(following):
                slots[index * steps // len(following)].append(tile)
            after += slots
    _check_stream_plan(rows, kc, chunks, prologue, after)
    return chunks, prologue, after


def _check_stream_plan(rows, kc, chunks, prologue, after):
    pairs = (rows + 1) // 2
    steps = [(j, p, k) for j, chunk in enumerate(chunks) for p in range(pairs) for k in chunk]
    if [k for chunk in chunks for k in chunk] != list(range(kc)) or len(after) != len(steps):
        raise ValueError("weight stream plan does not cover K in order")
    issued = prologue + [k for tiles in after for k in tiles]
    if issued != list(range(kc)):
        raise ValueError("weight stream plan must load every K tile once, in order")
    last_use = {}
    for index, (_, _, k) in enumerate(steps):
        last_use[k] = index
    loaded = set(prologue)
    live = len(prologue)
    peak = live
    for index, (_, _, k) in enumerate(steps):
        if k not in loaded:
            raise ValueError("weight stream plan uses a tile before loading it")
        if last_use[k] == index:
            live -= 1
        loaded.update(after[index])
        live += len(after[index])
        peak = max(peak, live)
    if peak > W_CHUNK_TILES:
        raise ValueError(f"weight stream plan holds {peak} weight registers (> {W_CHUNK_TILES})")
    return peak


def max_block_products():
    value = int(os.environ.get('ATLAS_QLOOP_BLOCK_PRODUCTS', DEFAULT_BLOCK_PRODUCTS))
    if not 2 <= value <= IMEM_BLOCK_PRODUCTS:
        raise ValueError('ATLAS_QLOOP_BLOCK_PRODUCTS must be in [2, 384]')
    return value


def block_words(rows, kc):
    return rows * kc * FP8_SLOT_WORDS + rows * BF16_SLOT_WORDS


def _budget(frame_words):
    return frame_words - RESTORATION_WORDS - SPILL_HEADROOM_WORDS


def needs_extended_frame(rows, kc):
    return block_words(rows, kc) > _budget(SPILL_FRAME_WORDS)


def blocked_a_rows(plan):
    """Return the M-block height for VMEM activation reuse, or None.

    Eligible: one batch, a shared rank-2 weight, scalar exponents, no fused
    epilogue and at least two M tiles. The block is the largest divisor of
    the M tile count, at most 16 and at most max_block_products() unrolled
    tile products per output column (default 192), whose activation and result slots fit beside restoration
    scratch and spill headroom: in the default bank-2 frame, otherwise in
    the opt-in frame ending at 1 MiB.
    """
    mc, nc, kc = ((value + 31) // 32 for value in (plan.m, plan.n, plan.k))
    weight_batch = plan.source.node(plan.operand_ids[1]).type.shape[:-2]
    if (mc < 2 or kc < 1 or
            (weight_batch and prod(weight_batch) != prod(plan.batch_shape)) or
            getattr(plan, "epilogue_precision", None) is not None or
            not all(geometry["mode"] == "scalar" for geometry in exponent_geometry(plan))):
        return None
    budget = _budget(EXTENDED_SPILL_FRAME_WORDS)
    for rows in range(min(mc, MAX_BLOCK_ROWS), 1, -1):
        if mc % rows == 0 and rows * kc <= max_block_products() and block_words(rows, kc) <= budget:
            return rows
    return None


def generated_dma(counts, rows=None, batch=1):
    """Generated Atlas DMA commands/bytes for one launch (scalar exponents hoisted)."""
    mc, nc, kc = counts
    a_loads = batch * mc * kc
    w_loads = batch * (mc // rows if rows else mc) * nc * kc
    stores, exponents = batch * mc * nc, 2
    return dict(activation_1k_loads=a_loads, weight_1k_loads=w_loads, output_2k_stores=stores,
                exponent_2k_loads=exponents, transfer_commands=a_loads + w_loads + stores + exponents,
                transfer_bytes=(a_loads + w_loads) * 1024 + (stores + exponents) * 2048)


def virtual_blocked(counts, addresses, output, *, rows, restoration, output_window_bytes,
                    batch_count=1, shared_weight=True, stream=None):
    """Emit typed virtual operations for the blocked schedule.

    ``stream`` (default: ATLAS_QLOOP_WEIGHT_STREAM) selects the streamed issue
    order of stream_plan; every row's MXU chain, readout boundary, restoration
    and store are the same operations either way.
    """
    mc, nc, kc = counts
    if stream is None:
        stream = weight_stream_enabled()
    plan = stream_plan(rows, kc) if stream else None
    if rows < 2 or mc % rows or kc < 1 or rows > MAX_BLOCK_ROWS or rows * kc > IMEM_BLOCK_PRODUCTS:
        raise ValueError("blocked activation reuse needs a dividing block of 2..16 rows and at most 384 products per column")
    if block_words(rows, kc) > _budget(EXTENDED_SPILL_FRAME_WORDS):
        raise ValueError("blocked activation slots exceed the 1 MiB VMEM frame")
    if restoration is None or not restoration.hoisted_scalar_pages:
        raise ValueError("blocked activation reuse requires hoisted scalar exponent restoration")
    a, w = addresses
    tile_a, tile_w, tile_y = 1024, 1024, 2048
    # With launch-invariant hoisted factors and no scalar fallback, the
    # restoration guard is taken once at entry and each admitted tile is
    # restored and stored inline in its column body, beside later compute.
    inline = bool(getattr(restoration, "hoist_factors", False) and not restoration.scalar_fallback)
    lines = [
        "module {",
        f"  func.func @looped_matmul() -> {STATE} attributes {{atlas.retain_bf16_accumulators, "
        + ("atlas.dram_extended_spill_frame, " if needs_extended_frame(rows, kc) else "") +
        f"atlas.input_dram_base = {a} : i64, atlas.output_dram_base = {output} : i64, "
        f"atlas.output_dram_bytes = {output_window_bytes} : i64}} {{",
        f'    %start = "atlas.virtual_start"() : () -> {STATE}',
    ]
    # Slots must be declared in the entry block, before restoration opens blocks.
    for i in range(rows):
        for k in range(kc):
            lines.append(f'    %blk_a{i}_{k} = "atlas.virtual_slot"() {{kind = "fp8", words = {FP8_SLOT_WORDS} : i32, '
                         f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {SLOT}')
    for i in range(rows):
        lines.append(f'    %blk_y{i} = "atlas.virtual_slot"() {{kind = "bf16", words = {BF16_SLOT_WORDS} : i32, '
                     f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {SLOT}')
    lines.extend(restoration.entry())
    entry_state = restoration.start_state

    def c(name, value):
        bits = value if value < 1 << 31 else value - (1 << 32)
        lines.append(f"    %{name} = arith.constant {bits} : i32")

    def effect(name, before, after, args, types, result=None, attr=""):
        lhs = f"%{after}, %{result[0]}" if result else f"%{after}"
        returns = f"({STATE}, {result[1]})" if result else STATE
        lines.append(f'    {lhs} = "atlas.virtual_{name}"(%{before}, ' + ", ".join(f"%{v}" for v in args)
                     + f") {attr} : ({STATE}, " + ", ".join(types) + f") -> {returns}")
        return after

    weight_t, acc_t = "!atlas.virtual_mxu_weight<1>", "!atlas.virtual_mxu_acc<1>"
    unit = "{unit = 1 : i32}"
    for i, (base, _, _) in enumerate(restoration.pages()):
        c("restore_" + ("l" if i == 0 else "r") + "base", base)
    c("zero_b", 0)
    c("a_initial", a)
    c("w_initial", w)
    c("y_initial", output)
    if inline:
        from .exponent_restoration import fast_factor_range
        lower, upper = fast_factor_range(restoration.plan)
        effect("restore", entry_state, "blk_verdict_s", ["restore_verdict"], [SLOT], ("blk_verdict", "i32"))
        lines += [
            "    %blk_admitted = arith.cmpi eq, %blk_verdict, %zero_b : i32",
            f"    cf.cond_br %blk_admitted, ^blk_admit(%blk_verdict_s : {STATE}), ^blk_refuse(%blk_verdict_s : {STATE}) "
            f'{{atlas.exponent_restoration_guard = "normal_pow2_v1", atlas.exponent_lower = {lower} : i32, '
            f"atlas.exponent_upper = {upper} : i32}}",
            # Refusal: every output tile becomes +0 and status is sticky 1,
            # the same final memory as the per-tile refusal path.
            f"  ^blk_refuse(%blk_refuse_s: {STATE}):",
            f'    %blk_zero_tile = "atlas.virtual_vpu_splat"() {{bits = 0 : i32}} : () -> {BF16}',
            f"    cf.br ^blk_z_header(%blk_refuse_s, %zero_b, %y_initial : {STATE}, i32, i32)",
            f"  ^blk_z_header(%blk_zs: {STATE}, %blk_z: i32, %blk_zy: i32):",
        ]
        c("blk_z_count", batch_count * mc * nc)
        c("blk_z_bytes", tile_y)
        c("blk_z_one", 1)
        lines += [
            "    %blk_z_more = arith.cmpi ult, %blk_z, %blk_z_count : i32",
            f"    cf.cond_br %blk_z_more, ^blk_z_body(%blk_zs : {STATE}), ^blk_z_done(%blk_zs : {STATE})",
            f"  ^blk_z_body(%blk_zb: {STATE}):",
            f'    %blk_z_stored = "atlas.virtual_dma_store_bf16"(%blk_zb, %blk_zero_tile, %blk_zy, %blk_z_bytes) : ({STATE}, {BF16}, i32, i32) -> {STATE}',
            "    %blk_z_next = arith.addi %blk_z, %blk_z_one : i32",
            "    %blk_zy_next = arith.addi %blk_zy, %blk_z_bytes : i32",
            f"    cf.br ^blk_z_header(%blk_z_stored, %blk_z_next, %blk_zy_next : {STATE}, i32, i32)",
            f"  ^blk_z_done(%blk_zd: {STATE}):",
            f'    %blk_status_s = "atlas.virtual_slot_store"(%blk_zd, %restore_status, %blk_z_one, %zero_b) {{kind = "sw", byte_offset = 0 : i32}} : ({STATE}, {SLOT}, i32, i32) -> {STATE}',
            f"    cf.br ^blk_done(%blk_status_s : {STATE})",
            f"  ^blk_admit(%blk_admit_s: {STATE}):",
        ]
        entry_state = "blk_admit_s"
    a_origin, w_origin, y_origin, m_exit = "a_initial", "w_initial", "y_initial", "blk_done"
    if batch_count > 1:
        # Each batch (attention head) stages its own activation block and
        # streams its own (or the shared) weight columns once per block.
        # A shared weight keeps its constant base; only per-batch weights are
        # carried as a proven nonwrapping address induction.
        wb_arg = "" if shared_weight else ", %w_initial"
        wb_par = "" if shared_weight else ", %blk_wb: i32"
        wb_ty = "" if shared_weight else ", i32"
        lines += [
            f"    cf.br ^blk_b_header(%{entry_state}, %zero_b, %a_initial{wb_arg}, %y_initial : {STATE}, i32, i32{wb_ty}, i32)",
            f"  ^blk_b_header(%blk_bs: {STATE}, %blk_b: i32, %blk_ab: i32{wb_par}, %blk_yb: i32):",
        ]
        c("blk_b_count", batch_count)
        lines += [
            "    %blk_b_more = arith.cmpi ult, %blk_b, %blk_b_count : i32",
            f"    cf.cond_br %blk_b_more, ^blk_b_body(%blk_bs : {STATE}), ^blk_done(%blk_bs : {STATE})",
            f"  ^blk_b_body(%blk_bb: {STATE}):",
        ]
        entry_state, a_origin, y_origin, m_exit = "blk_bb", "blk_ab", "blk_yb", "blk_b_next"
        w_origin = "w_initial" if shared_weight else "blk_wb"
    lines += [
        f"    cf.br ^blk_m_header(%{entry_state}, %zero_b, %{a_origin}, %{y_origin}, %zero_b : {STATE}, i32, i32, i32, i32)",
        f"  ^blk_m_header(%blk_ms: {STATE}, %blk_m: i32, %blk_arow: i32, %blk_yrow: i32, %blk_mrow: i32):",
    ]
    c("blk_m_count", mc // rows)
    lines += [
        "    %blk_m_more = arith.cmpi ult, %blk_m, %blk_m_count : i32",
        f"    cf.cond_br %blk_m_more, ^blk_m_body(%blk_ms : {STATE}), ^{m_exit}(%blk_ms : {STATE})",
        f"  ^blk_m_body(%blk_mb: {STATE}):",
    ]
    # Stage the activation block once: rows*kc contiguous source tiles.
    state, pointer = "blk_mb", "blk_arow"
    # Streamed: keep STAGING_LOOKAHEAD loads launched ahead of each save.
    lookahead = STAGING_LOOKAHEAD if stream else 0
    for t in range(rows * kc + lookahead):
        if t < rows * kc:
            if t:
                c(f"blk_ap{t}_step", tile_a)
                lines.append(f"    %blk_ap{t} = arith.addi %{pointer}, %blk_ap{t}_step : i32")
                pointer = f"blk_ap{t}"
            c(f"blk_al{t}_bytes", tile_a)
            state = effect("dma_load_fp8", state, f"blk_al{t}_s", [pointer, f"blk_al{t}_bytes"], ["i32", "i32"],
                           (f"blk_al{t}", FP8))
        s = t - lookahead
        if s >= 0:
            i, k = divmod(s, kc)
            state = effect("save", state, f"blk_as{s}_s", [f"blk_a{i}_{k}", f"blk_al{s}"], [SLOT, FP8])
    c("zero_n", 0)
    lines += [
        f"    cf.br ^blk_n_header(%{state}, %zero_n, %{w_origin}, %blk_yrow : {STATE}, i32, i32, i32)",
        f"  ^blk_n_header(%blk_ns: {STATE}, %n: i32, %blk_wcol: i32, %blk_ycol: i32):",
    ]
    c("blk_n_count", nc)
    lines += [
        "    %blk_n_more = arith.cmpi ult, %n, %blk_n_count : i32",
        f"    cf.cond_br %blk_n_more, ^blk_n_body(%blk_ns : {STATE}), ^blk_m_next(%blk_ns : {STATE})",
        f"  ^blk_n_body(%blk_nb: {STATE}):",
    ]
    # Weight column chunks per (block, column), in source K order. Partial
    # BF16 sums cross a chunk boundary through the row's result slot, which
    # is the same per-tile BF16 readout boundary as within a chunk.
    state, pointer = "blk_nb", "blk_wcol"
    if inline:
        state = effect("restore", state, "blk_fl_s", ["restore_factor_lhs"], [SLOT], ("blk_fl", BF16))
        state = effect("restore", state, "blk_fr_s", ["restore_factor_rhs0"], [SLOT], ("blk_fr", BF16))
    cursor = {"state": state, "pointer": pointer}

    def load_weight_tile(k):
        if k:
            c(f"blk_wp{k}_step", tile_w)
            lines.append(f"    %blk_wp{k} = arith.addi %{cursor['pointer']}, %blk_wp{k}_step : i32")
            cursor["pointer"] = f"blk_wp{k}"
        c(f"blk_w{k}_bytes", tile_w)
        cursor["state"] = effect("dma_load_fp8", cursor["state"], f"blk_w{k}_s", [cursor["pointer"], f"blk_w{k}_bytes"],
                                 ["i32", "i32"], (f"blk_w{k}", FP8))

    def carry_in(pair, start, value):
        for i in pair:
            carried = f"blk_carry{i}_{start}"
            cursor["state"] = effect("restore", cursor["state"], carried + "_s", [f"blk_y{i}"], [SLOT], (carried, BF16))
            value[i] = carried

    def product_step(first, pair, k, value):
        weight = f"blk_wt{first}_{k}"
        state = effect("mxu_load_weight", cursor["state"], weight + "_s", [f"blk_w{k}"], [FP8], (weight, weight_t), unit)
        for i in pair:
            act = f"blk_x{i}_{k}"
            state = effect("restore", state, act + "_s", [f"blk_a{i}_{k}"], [SLOT], (act, FP8))
            acc = f"blk_acc{i}_{k}"
            if k == 0:
                state = effect("mxu_reset", state, acc + "_s", [act, weight], [FP8, weight_t], (acc, acc_t))
            else:
                seed = f"blk_seed{i}_{k}"
                state = effect("mxu_load_acc_bf16", state, seed + "_s", [value[i]], [BF16], (seed, acc_t), unit)
                state = effect("mxu_accumulate", state, acc + "_s", [act, weight, seed],
                               [FP8, weight_t, acc_t], (acc, acc_t))
            result = f"blk_r{i}_{k}"
            state = effect("mxu_readout_bf16", state, result + "_s", [acc], [acc_t], (result, BF16))
            value[i] = result
        cursor["state"] = state

    def carry_out(pair, start, last_chunk, value):
        for i in pair:
            if inline and last_chunk:
                # (result * lhs) * rhs, exactly the hoisted vector restoration.
                lines.append(f'    %blk_o{i}_l = "atlas.virtual_vpu_binary"(%{value[i]}, %blk_fl) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}')
                lines.append(f'    %blk_o{i} = "atlas.virtual_vpu_binary"(%blk_o{i}_l, %blk_fr) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}')
                c(f"blk_o{i}_offset", i * nc * tile_y)
                lines.append(f"    %blk_o{i}_addr = arith.addi %blk_ycol, %blk_o{i}_offset : i32")
                c(f"blk_o{i}_bytes", tile_y)
                cursor["state"] = effect("dma_store_bf16", cursor["state"], f"blk_o{i}_s",
                                         [f"blk_o{i}", f"blk_o{i}_addr", f"blk_o{i}_bytes"], [BF16, "i32", "i32"])
                continue
            stem = f"blk_ys{i}" if last_chunk else f"blk_yc{i}_{start}"
            cursor["state"] = effect("save", cursor["state"], stem + "_s", [f"blk_y{i}", value[i]], [SLOT, BF16])

    if plan is None:
        chunks = [range(start, min(start + W_CHUNK_TILES, kc)) for start in range(0, kc, W_CHUNK_TILES)]
        for chunk in chunks:
            for k in chunk:
                load_weight_tile(k)
            for first in range(0, rows, 2):
                pair = list(range(first, min(first + 2, rows)))
                value = {}
                if chunk.start:
                    carry_in(pair, chunk.start, value)
                for k in chunk:
                    product_step(first, pair, k, value)
                carry_out(pair, chunk.start, chunk.stop == kc, value)
    else:
        chunks, prologue, after = plan
        for k in prologue:
            load_weight_tile(k)
        step = 0
        for chunk in chunks:
            for first in range(0, rows, 2):
                pair = list(range(first, min(first + 2, rows)))
                value = {}
                if chunk.start:
                    carry_in(pair, chunk.start, value)
                for k in chunk:
                    product_step(first, pair, k, value)
                    for tile in after[step]:
                        load_weight_tile(tile)
                    step += 1
                carry_out(pair, chunk.start, chunk.stop == kc, value)
    state = cursor["state"]
    if inline:
        lines.append(f"    cf.br ^blk_n_next(%{state} : {STATE})")
    else:
        c("zero_r", 0)
        lines += [
            f"    cf.br ^blk_r_header(%{state}, %zero_r, %blk_ycol : {STATE}, i32, i32)",
            f"  ^blk_r_header(%blk_rs: {STATE}, %blk_r: i32, %blk_yt: i32):",
        ]
        c("blk_r_count", rows)
        lines += [
            "    %blk_r_more = arith.cmpi ult, %blk_r, %blk_r_count : i32",
            f"    cf.cond_br %blk_r_more, ^blk_pick0(%blk_rs : {STATE}), ^blk_n_next(%blk_rs : {STATE})",
        ]
        # Dispatch the dynamic row to its static result slot; one restoration body.
        for j in range(rows - 1):
            lines.append(f"  ^blk_pick{j}(%blk_pick{j}_s: {STATE}):")
            c(f"blk_pick{j}_index", j)
            lines += [
                f"    %blk_pick{j}_is = arith.cmpi eq, %blk_r, %blk_pick{j}_index : i32",
                f"    cf.cond_br %blk_pick{j}_is, ^blk_take{j}(%blk_pick{j}_s : {STATE}), "
                + (f"^blk_pick{j + 1}(%blk_pick{j}_s : {STATE})" if j + 1 < rows - 1
                   else f"^blk_take{rows - 1}(%blk_pick{j}_s : {STATE})"),
            ]
        for j in range(rows):
            lines.append(f"  ^blk_take{j}(%blk_take{j}_s: {STATE}):")
            effect("restore", f"blk_take{j}_s", f"blk_take{j}_r", [f"blk_y{j}"], [SLOT], (f"blk_take{j}_v", BF16))
            lines.append(f"    cf.br ^blk_restore(%blk_take{j}_r, %blk_take{j}_v : {STATE}, {BF16})")
        lines.append(f"  ^blk_restore(%ss: {STATE}, %result: {BF16}):")
        lines.append("    %m = arith.addi %blk_mrow, %blk_r : i32")
        c("out_bytes", tile_y)
        lines.extend(restoration.tile(output_address="blk_yt", exponent_addresses=("restore_lbase", "restore_rbase")))
        c("blk_r_one", 1)
        c("blk_r_ystep", nc * tile_y)
        lines += [
            "    %blk_r_next = arith.addi %blk_r, %blk_r_one : i32",
            "    %blk_yt_next = arith.addi %blk_yt, %blk_r_ystep : i32",
            f"    cf.br ^blk_r_header(%stored, %blk_r_next, %blk_yt_next : {STATE}, i32, i32)",
        ]
    lines.append(f"  ^blk_n_next(%blk_nn: {STATE}):")
    c("blk_n_one", 1)
    c("blk_n_wstep", kc * tile_w)
    c("blk_n_ystep", tile_y)
    lines += [
        "    %blk_n_next_i = arith.addi %n, %blk_n_one : i32",
        "    %blk_wcol_next = arith.addi %blk_wcol, %blk_n_wstep : i32",
        "    %blk_ycol_next = arith.addi %blk_ycol, %blk_n_ystep : i32",
        f"    cf.br ^blk_n_header(%blk_nn, %blk_n_next_i, %blk_wcol_next, %blk_ycol_next : {STATE}, i32, i32, i32)",
        f"  ^blk_m_next(%blk_mn: {STATE}):",
    ]
    c("blk_m_one", 1)
    c("blk_m_astep", rows * kc * tile_a)
    c("blk_m_ystep", rows * nc * tile_y)
    c("blk_m_rstep", rows)
    lines += [
        "    %blk_m_next_i = arith.addi %blk_m, %blk_m_one : i32",
        "    %blk_arow_next = arith.addi %blk_arow, %blk_m_astep : i32",
        "    %blk_yrow_next = arith.addi %blk_yrow, %blk_m_ystep : i32",
        "    %blk_mrow_next = arith.addi %blk_mrow, %blk_m_rstep : i32",
        f"    cf.br ^blk_m_header(%blk_mn, %blk_m_next_i, %blk_arow_next, %blk_yrow_next, %blk_mrow_next : "
        f"{STATE}, i32, i32, i32, i32)",
    ]
    if batch_count > 1:
        c("blk_b_one", 1)
        c("blk_b_astep", mc * kc * tile_a)
        c("blk_b_ystep", mc * nc * tile_y)
        lines += [
            f"  ^blk_b_next(%blk_bn: {STATE}):",
            "    %blk_b_next_i = arith.addi %blk_b, %blk_b_one : i32",
            "    %blk_ab_next = arith.addi %blk_ab, %blk_b_astep : i32",
            "    %blk_yb_next = arith.addi %blk_yb, %blk_b_ystep : i32",
        ]
        if not shared_weight:
            c("blk_b_wstep", nc * kc * tile_w)
            lines.append("    %blk_wb_next = arith.addi %blk_wb, %blk_b_wstep : i32")
        lines.append(f"    cf.br ^blk_b_header(%blk_bn, %blk_b_next_i, %blk_ab_next{'' if shared_weight else ', %blk_wb_next'}, "
                     f"%blk_yb_next : {STATE}, i32, i32{'' if shared_weight else ', i32'}, i32)")
    lines += [
        f"  ^blk_done(%end: {STATE}):",
        *restoration.finish("end"),
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"
