# Exactness checker

Deploy's EXACT gate (`deployment_gate.exact`) runs `check_model.py` on the packaged bundle: it builds the generated host C as a shared library, runs it at the published addresses with every device launch executed by the pinned penguin-perfmodel (`penguin_model.PENGUIN_PIN`, built with `--features rtl-numerics`), compares the output bytes with the frozen expected output, and then runs a one-byte input mutation that must change an output. For a placed deploy with a BF16 input it also runs random ones, and the deploy compares their outputs with an independent replay. Staged deploys and `atlascc run OUT --simulate` run each step with the same `penguin_runtime.py`.

```
python check_model.py --bundle OUT/bundle --out OUT/exact --receipt OUT/check.json \
  --atlas-root ATLAS_SUPPORT_FILES [--flip-offset N]
```

The gate supplies every argument: the interpreter is `ATLAS_MODEL_CHECKER_PYTHON`, and `--atlas-root` is `toolchain.data_root()`. The gate hashes the Atlas interfaces and this directory's files before and after the run.

## Independent hardware goldens

Run the producer by path with PyTorch 2.10 on CPU and `ATLAS_TORCHAO_ROOT` set to the atlas-torchao checkout at `eea3fae`.

```sh
python python/atlas_mlir/exactness/goldens.py BUNDLE/fx NEW_DIRECTORY
```

For each native FP8 fixture it checks the saved file hashes and replays the unchanged graph against the saved outputs.
It binds each contraction to its export site, an attention product by the site that its pack tags name and any other by module path, and replays it on that site's unit with atlas-torchao's `hw_fixtures`, RNE scale restoration, and truncating bias.
MXU0 rounds after every product (`sa_linear_bits`), and MXU1 uses `numba` short-sum normalization.
The policy's `allowed_mxu` authorizes units, MXU1 alone when absent, and a site's own list may only narrow it.
A site with more than one authorized unit needs `--unit SITE=UNIT` with the unit the compiler selected, and any other choice is refused.
BF16 ReLU clears every sign-set word to zero and preserves all other bits.
An FP32 activation, RMSNorm, or softmax rounds its input to BF16 once, runs the BF16 row program, and widens the result. Its row in `seal.json` gives the difference from the exported operation.
Every sum and difference of BF16 tensors truncates like VADD_BF16 and VSUB_BF16, also where the export policy asks for nearest rounding (`chip_vadd` is `rn` on residual adds).
A constant in a BF16 sum, difference, or product is rounded once to BF16 first, where FX uses its FP32 value.
An FP32 operand of a sum, difference, or product is rounded the same way, and the result is widened. The row gives the rule and `input_cast`.
A product of two live packs whose exponents add to -134 or less reads 0, since its scale is below the smallest BF16 number, where FX keeps at most 2.95e-34 for a depth of 32.
A cumulative sum over rows of up to 32 values takes the `cumsum` program of Merlin's row programs for the Atlas design. It adds each row prefix pairwise in FP32, rounds it once to BF16, and fills the row with NaN when a sum is NaN. Any other cumulative sum keeps its captured semantics.
A timestep is a product of the integer steps of an input and frequencies that no input reaches, read only by sines and cosines. A slice or integer repeat_interleave that preserves the input shape keeps the same steps. A run checks only its inputs, so a step that the model first computes, casts, clones, or takes from a shorter slice leaves its sines and cosines on the host. Deploy refuses such a model today, since the host code would call `sinf`, which is not verified. Its three steps round the steps, the frequencies, and the angles to BF16 and take Penguin's VMUL, VSIN, and VCOS, approved for steps 0 to 99 and frequencies above 0 and at most 1, the range that was measured. The capture cannot see the range of a live step, so the deployed run checks each step before it starts. It refuses, with status -4, a step below 0, above 99, or so high that an angle passes 99. `last_step` of the input in `deployment.json` has the bound. A model whose first input holds the steps does not deploy, since the negative of the gate changes a byte of that input and the run refuses the changed step. The rows of its sines and cosines are measured from the exported angle, so they include the rounding of the angle, and give the largest absolute difference over finite pairs on the fixture as `largest_difference`, or null when there is none.
Over DiT's 128 frequencies a sine or cosine differs from FX by up to 0.371 for steps 0 to 99. Larger steps differ more, by up to 1.854 for steps 100 to 399 and up to 1.997 for steps 400 to 999, so the result can have the wrong sign. BF16 holds an angle above 100 coarsely, and from an angle of 512 the tables themselves fail, with a sine off by up to 1.0 and a cosine by up to 2.0 at the very angle they read. Rounding the angle on the host therefore does not rescue a schedule of 1,000 steps, which needs another way to compute the sine and cosine and a new decision.
atlas-torchao's own tables differ from Penguin on 1,024 inputs of the sine and of the cosine each, so the golden calls `penguin_numerics` and not those tables. Any other sine or cosine keeps its captured semantics.
A row has `approved_departure` true only for these departures, and `departure` names it:

- Truncated bias and residual adds
- BF16 RMSNorm and softmax, with an FP32 entry cast
- BF16 LayerNorm on the Atlas tables
- SiLU, sigmoid, and GELU of a BF16 input, with erf GELU in tanh form
- A timestep whose steps and frequencies on the fixture all lie in the range above

A residual adds a contraction to a value it was computed from. Every other row has it false and gives its basis under `departure`.
A product of two tensors and a negation take Penguin's product too. It equals the FX product except in the bytes of a NaN, and their row says so.
The seal lists each such site under `bf16_vpu_rows` with its words changed, largest and mean change in BF16 steps, and relative RMS error against FX on the same operands, or on the exported angle for a timestep.
The same numbers for the model outputs are under `outputs_against_export`, and `outputs_with_exported_rounding` has the digests of a replay that runs every vector operation as exported, also ReLU, as atlas-torchao's own MXU1 fixtures do.
Other operations retain their captured semantics.
Use these goldens only when the selected units and arithmetic agree with that scope.

The producer uses `safetensors.torch`, the pinned exporter sources, and for vector rows the sibling `penguin_numerics`.
It writes `goldens.safetensors` with the original output keys and `seal.json` with each site's unit and the input, output, source, and file digests.
Keep the seal with the export before compiling or comparing an image.

## Reference model

Build penguin-perfmodel at `PENGUIN_PIN` with RTL numerics, then point `ATLAS_PENGUIN_ROOT` at the clean checkout. `PENGUIN_PIN` in `penguin_model.py` is the one record of the pin; its docstring says which branch it is, and the deploy gate, the staged step runner, the device reference, and the package workflow read it from there.

```
git -C "$ATLAS_PENGUIN_ROOT" checkout "$(python -B -c 'import penguin_model; print(penguin_model.PENGUIN_PIN)')"
python penguin_model.py "$ATLAS_PENGUIN_ROOT"
```

The binary is `target/release/npu-model-rs` under the root. Its SHA-256 must match the locked release recorded in the adjacent `npu-model-rs.build.json` before it can run. `penguin_identity` refuses a checkout with the wrong pin or changes in the checked paths and a binary that does not report the `atlas` hardware and `rtl` numerics.

`penguin_model.py` runs the binary once per launch. It writes `program.bin`, preloads memory with `--dram` and `--vmem`, reads it back with `--dump-dram` and `--dump-vmem`, and takes cycles, halt, error, and every executed DMA transfer from `--json`. It parses per-unit instruction and busy-cycle counts from stdout and can request the Kanata trace.

`penguin_runtime.py` holds `PenguinFunctionalRuntime`, which serves the generated host's callbacks, checks each launch's outputs and memory, and writes the `runtime.json` record. Where the host and the device share one window, the host of `check_model.py` copies to and from it with the board's direct access instead of callbacks. `check_model.py` runs the host with that window locked from the start write of a launch to the poll that reports its halt, so a host that reads or writes it in between ends the check with a memory fault, whatever the values are. A launch that fails does not lock it and is refused for its own error. The check also refuses a host that does not wait for the last launch. Before the first write, every byte of the window outside the inputs, the state inputs, the outputs, and the constants reads 0x7f. A host that leaves out a copy can use wrong bytes, and the check refuses it if that changes an output. It passes `--interlocked`, so the model stalls on the hazards it models. Penguin models row and port conflicts but omits the vector LSU path hold, so same-path issues can be 32 cycles apart in Penguin, while the RTL floor is 35 cycles; the issue table and `tools/check_delay_floors.py` add that floor. Every launch starts its registers and MXU buffers from `--seed 217` (`penguin_model.REGISTER_SEED`, which `run_program` passes on every launch), a fixed nonzero state, so a read before a write changes results and every run is reproducible. Each transfer's physical bus address and memory domain must match the declared device window. DDR transfers must stay in DRAM, and only DDR loads may reach the following resident arena. On-chip transfers must stay inside the declared VMEM aperture. The local VMEM offset and length must also fit. Composed raw device regions use the same audit. Every launch requires a Kanata trace. The checker matches the trace's load and store counts to the transfer list and includes DMA configurations when comparing to the DMA0 instruction count. The receipt keeps `bounds_checked_before_execution: false`, because penguin reports transfers only after it runs, and adds `bounds_checked_per_transfer: true` with the transfer count. The active-window readback and immutable-range checks also apply.

`penguin_numerics.py` builds `penguin_rtl_math/lib.rs`, a C ABI over penguin-perfmodel's `rtl-math` crate, so Python numerics oracles use the model's own arithmetic. It builds once, into the checkout's `target` folder, so the owner of a shared checkout has to run it before anyone who cannot write there.

## Independence

The gate runs this file by path, never as `atlas_mlir.exactness`, so `atlas_mlir/__init__.py` and the compiler are not imported. The directory has no `__init__.py`; its modules import one another by name, and `sources.py` first loads each of them, and Atlas's decoder, from the files the gate hashed: `tools` becomes a package of `--atlas-root`'s `tools/` alone, so neither the import path's order nor a same-named module or package elsewhere can supply other code, and a name already loaded from another file is refused. The staged step workers (`chiprunner/composed_sim.py` and `ddr_sim.py`) bind the same way. Outside this directory the modules load only these declared interfaces:

- penguin-perfmodel at the pinned revision, run as a subprocess, whose checkout and binary `penguin_identity` checks before and after execution.
- Atlas's instruction decoder, `tools/check_program_decode.py` (with `tools/check_variant_inventory.py`), `docs/selected-variant-inventory.json`, and `tools/model_instructions.py`, which reads the model's ISA table and encodes words.
- numpy, torch, `safetensors.torch`, gcc, and git.

`test/test_exactness_imports.py` checks the import statements here; `test/test_exactness_isolation.py` runs the checker's and a step worker's binding and execution in a fresh interpreter with an import audit hook, and fails on a compiler module loaded at any depth (dynamic imports included) or a declared module loaded from another file. Outside a kit, the step worker's runner also reads its memory windows from the SoC declaration (`atlas_mlir_native.soc`); the checker does not.
