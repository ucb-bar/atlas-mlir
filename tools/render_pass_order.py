#!/usr/bin/env python3
"""Render a sparse 16:9 slide figure for the scheduled native Atlas pipeline."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "Liberation Sans", "svg.fonttype": "none",
                     "pdf.fonttype": 42, "savefig.facecolor": "white"})
fig = plt.figure(figsize=(16, 9), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1600), ylim=(900, 0))
ax.axis("off")
ink, muted, blue = "#20252B", "#65717B", "#27628C"
ax.text(80, 112, "Atlas-MLIR pass order", fontsize=35, weight="bold", color=ink, va="center")
ax.text(82, 163, "From typed tiles to verified device code", fontsize=19, color=muted, va="center")

stages = [
    ("Lower\ntiles", "Tile → virtual IR"),
    ("Reuse\noperands", "Shared FP8 inputs"),
    ("Schedule\noperations", "DMA + compute"),
    ("Allocate\nresources", "Registers + spills"),
    ("Finalize\ntiming", "Waits + issue delays"),
    ("Verify\n& emit", "Device image"),
]
for index, (title, detail) in enumerate(stages):
    x = 80 + index * 244
    focus = index in (1, 2)
    ax.add_patch(FancyBboxPatch((x, 305), 220, 270, boxstyle="round,pad=0,rounding_size=10",
                               linewidth=1.15, edgecolor="#9DBAD0" if focus else "#D9DFE4",
                               facecolor="#F0F6FA" if focus else "#FAFBFC"))
    ax.text(x + 110, 341, f"{index + 1:02d}", fontsize=12, color=blue if focus else "#8A959E",
            ha="center", va="center")
    ax.text(x + 110, 422, title, fontsize=23, weight="bold", color=blue if focus else ink,
            ha="center", va="center", linespacing=1.25)
    ax.text(x + 110, 526, detail, fontsize=13.5, color=muted, ha="center", va="center")
    if index < len(stages) - 1:
        ax.add_patch(FancyArrowPatch((x + 224, 440), (x + 240, 440), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=1.2, color="#8C98A1"))

ax.plot([80, 1520], [664, 664], color="#E3E7EB", linewidth=0.8)
ax.text(800, 708, "Ordered K32 accumulation   ·   Bounded resources   ·   Verified DMA and timing",
        fontsize=16, color=muted, ha="center", va="center")
ax.text(1520, 832, "Scheduled native path", fontsize=11, color="#8A959E", ha="right")
for suffix in ("png", "svg", "pdf"):
    fig.savefig(OUT / f"atlas-pass-order.{suffix}", dpi=240)
svg = OUT / "atlas-pass-order.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
plt.close(fig)
print(OUT / "atlas-pass-order.png")
