# Atlas target transformations

`pipeline.json` selects registered Atlas passes by dialect boundary. The passes
after `tile` run on Atlas virtual IR, after the physical buffer ABI is assigned
and before machine scheduling. Passes after `isa` run on the scheduled machine
IR before LLVM lowering and encoding. The driver records their execution order
in `compile.json`.

The immutable-weight reuse pass is implemented in `lib/AtlasImmutableWeightReuse.cpp`.
Merlin performs upstream fusion and dispatch selection using `global-opt/plan.json`.
