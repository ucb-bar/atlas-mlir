# Exactness checker

Deploy's EXACT gate (`deployment_gate.exact`) runs `check_model.py` on the packaged bundle: it builds the generated host C as a shared library, runs it at the published addresses with every device launch executed by the pinned penguin-perfmodel (`penguin_model.PENGUIN_PIN`, built with `--features rtl-numerics`), compares the output bytes with the frozen expected output, and then runs a one-byte input mutation that must change an output. Staged deploys and `atlascc run OUT --simulate` run each step with the same `penguin_runtime.py`.

```
python check_model.py --bundle OUT/bundle --out OUT/exact --receipt OUT/check.json \
  --atlas-root ATLAS_SUPPORT_FILES [--flip-offset N]
```

The gate supplies every argument: the interpreter is `ATLAS_MODEL_CHECKER_PYTHON`, and `--atlas-root` is `toolchain.data_root()`. The gate hashes the Atlas interfaces and this directory's files before and after the run.

## Reference model

Build penguin-perfmodel at `PENGUIN_PIN` with RTL numerics, then point `ATLAS_PENGUIN_ROOT` at the clean checkout. `PENGUIN_PIN` in `penguin_model.py` is the one record of the pin; its docstring says which branch it is, and the deploy gate, the staged step runner, the device reference, and the package workflow read it from there.

```
git -C "$ATLAS_PENGUIN_ROOT" checkout "$(python -B -c 'import penguin_model; print(penguin_model.PENGUIN_PIN)')"
python penguin_model.py "$ATLAS_PENGUIN_ROOT"
```

The binary is `target/release/npu-model-rs` under the root. Its SHA-256 must match the locked release recorded in the adjacent `npu-model-rs.build.json` before it can run. `penguin_identity` refuses a checkout with the wrong pin or changes in the checked paths and a binary that does not report the `atlas` hardware and `rtl` numerics.

`penguin_model.py` runs the binary once per launch. It writes `program.bin`, preloads memory with `--dram` and `--vmem`, reads it back with `--dump-dram` and `--dump-vmem`, and takes cycles, halt, error, and every executed DMA transfer from `--json`. It parses per-unit instruction and busy-cycle counts from stdout and can request the Kanata trace.

`penguin_runtime.py` holds `PenguinFunctionalRuntime`, which serves the generated host's callbacks, checks each launch's outputs and memory, and writes the `runtime.json` record. It passes `--interlocked`, so the model stalls on the hazards it models. Penguin models row and port conflicts but omits the vector LSU path hold, so same-path issues can be 32 cycles apart in Penguin, while the RTL floor is 35 cycles; the issue table and `tools/check_delay_floors.py` add that floor. Every launch starts its registers and MXU buffers from `--seed 217` (`penguin_model.REGISTER_SEED`, which `run_program` passes on every launch), a fixed nonzero state, so a read before a write changes results and every run is reproducible. Each transfer's physical bus address and memory domain must match the declared device window. DDR transfers must stay in DRAM, and only DDR loads may reach the following resident arena. On-chip transfers must stay inside the declared VMEM aperture. The local VMEM offset and length must also fit. Composed raw device regions use the same audit. Every launch requires a Kanata trace. The checker matches the trace's load and store counts to the transfer list and includes DMA configurations when comparing to the DMA0 instruction count. The receipt keeps `bounds_checked_before_execution: false`, because penguin reports transfers only after it runs, and adds `bounds_checked_per_transfer: true` with the transfer count. The active-window readback and immutable-range checks also apply.

`penguin_numerics.py` builds `penguin_rtl_math/lib.rs`, a C ABI over penguin-perfmodel's `rtl-math` crate, so Python numerics oracles use the model's own arithmetic. It builds once, into the checkout's `target` folder, so the owner of a shared checkout has to run it before anyone who cannot write there.

## Independence

The gate runs this file by path, never as `atlas_mlir.exactness`, so `atlas_mlir/__init__.py` and the compiler are not imported. The directory has no `__init__.py`; its modules import one another by name, and `sources.py` first loads each of them, and Atlas's decoder, from the files the gate hashed: `tools` becomes a package of `--atlas-root`'s `tools/` alone, so neither the import path's order nor a same-named module or package elsewhere can supply other code, and a name already loaded from another file is refused. The staged step workers (`chiprunner/composed_sim.py` and `ddr_sim.py`) bind the same way. Outside this directory the modules load only these declared interfaces:

- penguin-perfmodel at the pinned revision, run as a subprocess, whose checkout and binary `penguin_identity` checks before and after execution.
- Atlas's instruction decoder, `tools/check_program_decode.py` (with `tools/check_variant_inventory.py`), `docs/selected-variant-inventory.json`, and `tools/model_instructions.py`, which reads the model's ISA table and encodes words.
- numpy, torch, `safetensors.torch`, gcc, and git.

`test/test_exactness_imports.py` checks the import statements here; `test/test_exactness_isolation.py` runs the checker's and a step worker's binding and execution in a fresh interpreter with an import audit hook, and fails on a compiler module loaded at any depth (dynamic imports included) or a declared module loaded from another file. Outside a kit, the step worker's runner also reads its memory windows from the SoC declaration (`atlas_mlir_native.soc`); the checker does not.
