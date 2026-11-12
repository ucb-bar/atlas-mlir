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
                    batch_count=1, shared_weight=True):
    """Emit typed virtual operations for the blocked schedule."""
    mc, nc, kc = counts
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
    for t in range(rows * kc):
        i, k = divmod(t, kc)
        if t:
            c(f"blk_ap{t}_step", tile_a)
            lines.append(f"    %blk_ap{t} = arith.addi %{pointer}, %blk_ap{t}_step : i32")
            pointer = f"blk_ap{t}"
        c(f"blk_al{t}_bytes", tile_a)
        state = effect("dma_load_fp8", state, f"blk_al{t}_s", [pointer, f"blk_al{t}_bytes"], ["i32", "i32"],
                       (f"blk_al{t}", FP8))
        state = effect("save", state, f"blk_as{t}_s", [f"blk_a{i}_{k}", f"blk_al{t}"], [SLOT, FP8])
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
    for start in range(0, kc, W_CHUNK_TILES):
        chunk = range(start, min(start + W_CHUNK_TILES, kc))
        last_chunk = chunk.stop == kc
        for k in chunk:
            if k:
                c(f"blk_wp{k}_step", tile_w)
                lines.append(f"    %blk_wp{k} = arith.addi %{pointer}, %blk_wp{k}_step : i32")
                pointer = f"blk_wp{k}"
            c(f"blk_w{k}_bytes", tile_w)
            state = effect("dma_load_fp8", state, f"blk_w{k}_s", [pointer, f"blk_w{k}_bytes"], ["i32", "i32"],
                           (f"blk_w{k}", FP8))
        for first in range(0, rows, 2):
            pair = list(range(first, min(first + 2, rows)))
            value = {}
            if start:
                for i in pair:
                    carried = f"blk_carry{i}_{start}"
                    state = effect("restore", state, carried + "_s", [f"blk_y{i}"], [SLOT], (carried, BF16))
                    value[i] = carried
            for k in chunk:
                weight = f"blk_wt{first}_{k}"
                state = effect("mxu_load_weight", state, weight + "_s", [f"blk_w{k}"], [FP8], (weight, weight_t), unit)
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
            for i in pair:
                if inline and last_chunk:
                    # (result * lhs) * rhs, exactly the hoisted vector restoration.
                    lines.append(f'    %blk_o{i}_l = "atlas.virtual_vpu_binary"(%{value[i]}, %blk_fl) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}')
                    lines.append(f'    %blk_o{i} = "atlas.virtual_vpu_binary"(%blk_o{i}_l, %blk_fr) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}')
                    c(f"blk_o{i}_offset", i * nc * tile_y)
                    lines.append(f"    %blk_o{i}_addr = arith.addi %blk_ycol, %blk_o{i}_offset : i32")
                    c(f"blk_o{i}_bytes", tile_y)
                    state = effect("dma_store_bf16", state, f"blk_o{i}_s", [f"blk_o{i}", f"blk_o{i}_addr", f"blk_o{i}_bytes"],
                                   [BF16, "i32", "i32"])
                    continue
                stem = f"blk_ys{i}" if last_chunk else f"blk_yc{i}_{start}"
                state = effect("save", state, stem + "_s", [f"blk_y{i}", value[i]], [SLOT, BF16])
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
