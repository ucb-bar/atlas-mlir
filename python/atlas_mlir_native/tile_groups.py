"""Bounded N grouping for the authored native deployment path.

This policy is independent of operand values and expected outputs. Larger groups
must reduce device traffic without increasing launches. The compiler still
proves allocation, reuse, image capacity, timing, and DMA legality.
"""

from dataclasses import dataclass

POLICY = "bounded-n-v1"
IMAGE_POLICY = "grouped-n-v1"
# Bound compile work and retained FP8 lifetimes, rather than filling every ABI
# slot. This is a policy cap; allocation verification remains authoritative.
MAX_PANELS = 24
GROUPS = (4, 2, 1)


class GroupReuseUnavailable(ValueError):
    """A successfully compiled group did not retain its repeated operands."""


def segments(geometry, k, groups):
    if groups == 1:
        return tuple(geometry.segments(k))
    if groups not in GROUPS or groups > geometry.output_slots or k < 1:
        raise ValueError("unsupported native output group")
    remaining = (k + geometry.tile_k - 1) // geometry.tile_k
    result = []
    while remaining:
        seeded = bool(result)
        capacity = (geometry.input_slots - (groups if seeded else 0)) // (groups + 1)
        panels = min(remaining, capacity, MAX_PANELS)
        if panels < 1:
            raise ValueError("ABI cannot hold a grouped continuation")
        result.append((panels, seeded))
        remaining -= panels
    return tuple(result)


@dataclass(frozen=True)
class GroupPlan:
    groups: int
    segments: tuple
    launches: int
    read_bytes: int
    write_bytes: int

    def improves(self, baseline, *, baseline_repeats=1):
        return (self.launches <= baseline.launches * baseline_repeats
                and self.read_bytes + self.write_bytes
                < (baseline.read_bytes + baseline.write_bytes) * baseline_repeats)

    def record(self):
        return dict(policy=POLICY, axis="n", groups=self.groups,
                    segments=[dict(panels=p, seeded=s) for p, s in self.segments],
                    launches_per_m_tile=self.launches,
                    dma_read_bytes_per_m_tile=self.read_bytes,
                    dma_write_bytes_per_m_tile=self.write_bytes)


def _plan(geometry, parts, groups, batches):
    reads = sum((groups + 1) * panels * geometry.register_bytes
                + (groups * geometry.result_bytes if seeded else 0)
                for panels, seeded in parts)
    writes = len(parts) * groups * geometry.result_bytes
    return GroupPlan(groups, parts, batches * len(parts), batches * reads, batches * writes)


def row_pairs_improve(geometry, n, k, baseline):
    columns = -(-n // geometry.tile_n)
    parts = tuple(geometry.segments(k, row_tiles=2))
    return _plan(geometry, parts, 2, columns).improves(baseline, baseline_repeats=2)


def candidates(geometry, n, k, *, enabled=True):
    if min(n, k) < 1:
        raise ValueError("positive contraction extents required")
    tiles = (n + geometry.tile_n - 1) // geometry.tile_n

    def plan(groups):
        return _plan(geometry, segments(geometry, k, groups), groups, tiles // groups)

    baseline = plan(1)
    choices = []
    if enabled:
        for groups in GROUPS[:-1]:
            # Do not compute dummy output tiles. A partial last physical tile
            # is fine; its padding is identical to the singleton baseline.
            if tiles % groups or groups > geometry.output_slots:
                continue
            try:
                choice = plan(groups)
            except ValueError:
                continue
            if choice.improves(baseline):
                choices.append(choice)
    return tuple(sorted(choices, key=lambda p: (p.read_bytes + p.write_bytes, p.launches, p.groups))) + (baseline,)
