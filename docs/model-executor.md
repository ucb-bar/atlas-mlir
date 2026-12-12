# Whole-operator execution on the Atlas functional model

Model workloads call `ModelExecutor(spec, cache_dir).contract(lhs_codes, rhs_codes)` with CPU byte matrices `[M,K]` and `[N,K]` containing admitted E4M3 codes. The executor returns the raw logical `[M,N]` BF16 result. The surrounding workload owns quantization, power-of-two restoration, bias and other host operations. Call `close()` after the forward.

Each image launch runs in penguin-perfmodel (`tools/run_model_images.py`), the Atlas reference model that EXACT and staged steps use.

Every image starts as a typed PyTorch tile program. model2MLIR captures it, Merlin checks and places its tile operations, and the OOT compiler emits the Atlas machine program and physical argument ABI. The executor reuses each program across output tiles, pads edge M/N/K lanes with positive zero and trims the final result. The selected implementation queries the actual compiled allocator with `atlas-emit --tile-abi`. It checks the mapping M/N/K, reduction width, FP8 and BF16 storage sizes, instruction register widths and spans, and VMEM/IMEM geometry against that native ABI. The usable input window is the smaller of the allocator reservation and the design's input bank. In the ModelExecutor raw tile ABI, each FP8 operand or BF16 seed reserves one BF16-sized slot. Authored deployment uses the packed FP8 ports described in the [Merlin OOT guide](merlin-oot.md). With `S` slots, the first image fits `floor(S/2)` panels and each continuation fits `floor((S-1)/2)`. The current 262,144-byte window and 2,048-byte slot give 128 slots, hence 64 and 63 panels respectively. This capacity comes from VMEM. The separate register allocator schedules physical register lifetimes. The physical BF16 output bytes feed the next program in order. One logical matrix operation can therefore comprise many image launches with separately bound operands.

`receipt()["tile_abi"]` records the selected layout. Every compiled `abi.json` carries the same `geometry`, which the service reads to pad, transfer, unpack and trim the live tensors.

Follow `receipt()["calls"][i]["image_directories"]` to each compiled program and ABI. Its parent contains the PyTorch export, model2MLIR source and placed `merlin_iface` module. The parent cache entry's `ready.json` authenticates the finished build, including source code, policy, native compiler binaries and output digests. A cross-process lock and atomic publication protect concurrent builds. Receipts bind actual operand bytes, logical output words, image and ABI hashes, native libraries, model pin and the model-service source. Instruction totals count executed words across simulator launches.

## Run the acceptance tests

`ATLAS_PENGUIN_ROOT` names the clean penguin-perfmodel checkout at the pin (`python/atlas_mlir/exactness/penguin_model.py`), and `ATLAS_MODEL_CHECKER_PYTHON` the interpreter with NumPy that runs `tools/run_model_images.py`.

With Merlin, model2MLIR and the Atlas OOT Python package in the frontend environment, set `MERLIN_OOT_DESIGN` to the selected Atlas spec and run the acceptance tests.

```sh
export MERLIN_OOT_DESIGN="$MERLIN/examples/designs/atlas/spec"
"$FRONTEND_PYTHON" -m pytest -q "$ATLAS_OOT/tests/test_model_executor.py"
```

The service decodes the actual machine words, checks byte-for-byte re-encoding, and executes each image in the pinned penguin-perfmodel with its RTL numerics. Tests compare every BF16 word against an independent integer model for a rectangular product and a multi-image reduction, including a nonzero seed preserved across a zero continuation row. The resulting evidence establishes the tested functional outputs. RTL timing, cycles and silicon measurements require separate experiments.
