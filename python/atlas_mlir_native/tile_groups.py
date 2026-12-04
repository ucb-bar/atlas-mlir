"""Bounded N grouping for the authored native deployment path.

This policy is independent of operand values and expected outputs. Larger groups
must reduce device traffic without increasing launches. The compiler still
proves allocation, reuse, image capacity, timing, and DMA legality.
"""

from dataclasses import dataclass

from merlin.compiler.schedule.slice_sizes import uniform_slice_elements

POLICY = "bounded-n-v1"
IMAGE_POLICY = "grouped-n-v1"
# Bound compile work and retained FP8 lifetimes, rather than filling every ABI
# slot. This is a policy cap; allocation verification remains authoritative.
MAX_PANELS = 24
EXTENDED_MAX_PANELS = 26
GROUPS = (8, 4, 2, 1)
DEFAULT_MAX_GROUPS = 4


class GroupReuseUnavailable(ValueError):
    """A successfully compiled group did not retain its repeated operands."""


def segments(geometry, k, groups, *, uniform_continuations=False, packed_inputs=False, extended=False, balanced=False):
    if groups == 1:
        return tuple(geometry.segments(k))
    if groups not in GROUPS or groups > geometry.output_slots or k < 1:
        raise ValueError("unsupported native output group")
    remaining = (k + geometry.tile_k - 1) // geometry.tile_k
    result = []
    panel_limit = EXTENDED_MAX_PANELS if extended and packed_inputs else MAX_PANELS
    while remaining:
        seeded = bool(result)
        capacity = geometry.group_panel_capacity(groups, seeded, packed_inputs)
        panels = min(remaining, capacity, panel_limit)
        if panels < 1:
            raise ValueError("ABI cannot hold a grouped continuation")
        result.append((panels, seeded))
        remaining -= panels
    if balanced and len(result) > 1:
        total = sum(panels for panels, _ in result)
        limit = min(panel_limit, geometry.group_panel_capacity(groups, True, packed_inputs))
        width = uniform_slice_elements(total, limit)
        if total == width * len(result):
            return tuple((width, seeded) for _, seeded in result)
    if uniform_continuations and len(result) >= 3:
        # Move the short tail into the reset image. The first segment has at
        # least the capacity of a seeded segment, so it remains nonempty.
        # The callback still visits every K32 panel in ascending order.
        unused = result[1][0] - result[-1][0]
        result[0] = (result[0][0] - unused, False)
        result[-1] = result[1]
    return tuple(result)


@dataclass(frozen=True)
class GroupPlan:
    groups: int
    segments: tuple
    launches: int
    read_bytes: int
    write_bytes: int
    matrices: int = 1
    shared_weights: bool = False

    def record(self):
        record = dict(policy=POLICY, axis="n", groups=self.groups,
                    segments=[dict(panels=p, seeded=s) for p, s in self.segments],
                    launches_per_m_tile=self.launches,
                    dma_read_bytes_per_m_tile=self.read_bytes,
                    dma_write_bytes_per_m_tile=self.write_bytes)
        if self.matrices > 1:
            record.update(axis="batch+n", matrices_per_launch=self.matrices,
                          outputs_per_image=self.groups * self.matrices)
        if self.shared_weights:
            record["shared_rhs"] = True
        return record


def candidates(geometry, n, k, *, enabled=True, max_groups=DEFAULT_MAX_GROUPS,
               uniform_continuations=False, activation_rows=None, fixed_groups=False, compact_results=False, packed_inputs=False,
               extended_continuations=False, uniform_extended=False, balanced=False):
    if activation_rows is not None and not 0 < activation_rows < geometry.tile_m:
        raise ValueError("activation prefix must contain a positive, partial M tile")
    if min(n, k) < 1:
        raise ValueError("positive contraction extents required")
    if max_groups not in (4, 8):
        raise ValueError('native output group limit must be 4 or 8')
    tiles = (n + geometry.tile_n - 1) // geometry.tile_n

    def plan(groups, rows, parts=None):
        if parts is None:
            parts = segments(geometry, k, groups, uniform_continuations=uniform_continuations, packed_inputs=packed_inputs, balanced=balanced)
        batches = tiles // groups
        activation_bytes = (rows * geometry.tile_k if groups > 1 and rows is not None
                            else geometry.register_bytes)
        seed_bytes, output_bytes = (geometry.compact_result_sizes(rows) if compact_results and groups > 1 and rows is not None
                                    else (geometry.result_bytes, geometry.result_bytes))
        reads = sum((groups * geometry.register_bytes + activation_bytes) * p
                    + (groups * seed_bytes if seeded else 0)
                    for p, seeded in parts)
        writes = len(parts) * groups * output_bytes
        return GroupPlan(groups, parts, batches * len(parts), batches * reads, batches * writes)

    rank_rows = None if fixed_groups else activation_rows
    baseline = plan(1, rank_rows)
    choices = []
    if enabled:
        for groups in GROUPS[:-1]:
            # Do not compute dummy output tiles. A partial last physical tile
            # is fine; its padding is identical to the singleton baseline.
            if groups > max_groups or tiles % groups or groups > geometry.output_slots:
                continue
            try:
                choice = plan(groups, rank_rows)
            except ValueError:
                continue
            options = [choice]
            if (extended_continuations or uniform_extended) and packed_inputs:
                longer = segments(geometry, k, groups, uniform_continuations=True, packed_inputs=True,
                                  extended=True)
                if longer != choice.segments and (len(longer) < len(choice.segments)
                        or uniform_extended and len(longer) == len(choice.segments) and len(longer) >= 3):
                    # At equal launches and bytes, uniform-26 prefers the
                    # same seeded image across reduction lengths. Keep the
                    # original candidate if the extended image fails reuse.
                    options.insert(0, plan(groups, rank_rows, longer))
            choices.extend(candidate for candidate in options if candidate.launches <= baseline.launches
                           and candidate.read_bytes + candidate.write_bytes < baseline.read_bytes + baseline.write_bytes)
    ranked = tuple(sorted(choices, key=lambda p: (p.read_bytes + p.write_bytes, p.launches, p.groups))) + (baseline,)
    if fixed_groups and activation_rows is not None:
        # Keep the full-payload preference and fallback order. Publish the
        # actual transfer sizes of the specialized images for every choice.
        return tuple(plan(choice.groups, activation_rows, choice.segments) for choice in ranked)
    return ranked
