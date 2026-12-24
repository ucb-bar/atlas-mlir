# Placement and weight reuse

Merlin checks source equations, storage and SSA dependencies before placement. The OOT requests the largest legal region in [the placement policy](policy.json). Each model47 K32 partial must round to BF16 before its use as a seed. Scale restoration and source bias follow the final readout. A float bias cannot seed this operation.

The driver runs [immutable weight reuse](../../lib/AtlasImmutableWeightReuse.cpp) on Atlas virtual IR before compiling to machine instructions. The pass checks that each repeated FP8 input has only weight uses, equal boundary index or explicit address and size, no overlapping writes, and a feasible physical allocation. Distinct inputs with equal sampled bytes cannot establish reuse. A section with one product can exercise the pipeline without removing any loads.
