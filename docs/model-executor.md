# Whole-operator execution on the Atlas functional model

Model workloads call `ModelExecutor(spec, cache_dir).contract(lhs_codes, rhs_codes)` with CPU byte matrices `[M,K]` and `[N,K]` containing admitted E4M3 codes. The executor returns the raw logical `[M,N]` BF16 result. The surrounding workload owns quantization, power-of-two restoration, bias and other host operations. Call `close()` after the forward.

Every image starts as a typed PyTorch tile program. model2MLIR captures it, Merlin checks and places its tile operations, and the OOT compiler emits the Atlas machine program and physical argument ABI. The executor reuses each program across output tiles, pads edge M/N/K lanes with positive zero and trims the final result. The selected implementation queries the actual compiled allocator with `atlas-emit --tile-abi`. It checks the mapping M/N/K, reduction width, FP8 and BF16 storage sizes, instruction register widths and spans, and VMEM/IMEM geometry against that native ABI. The usable input window is the smaller of the allocator reservation and the design's input bank. Each FP8 operand or BF16 seed reserves one BF16-sized slot. With `S` slots, the first image fits `floor(S/2)` panels and each continuation fits `floor((S-1)/2)`. The current 262,144-byte window and 2,048-byte slot give 128 slots, hence 64 and 63 panels respectively. This capacity comes from VMEM. The separate register allocator schedules physical register lifetimes. The physical BF16 output bytes feed the next program in order. One logical matrix operation can therefore comprise many image launches with separately bound operands.

`receipt()["tile_abi"]` records the selected layout. Every compiled `abi.json` carries the same `geometry`, which the service reads to pad, transfer, unpack and trim the live tensors.

Follow `receipt()["calls"][i]["image_directories"]` to each compiled program and ABI. Its parent contains the PyTorch export, model2MLIR source and placed `merlin_iface` module. The parent cache entry's `ready.json` authenticates the finished build, including source code, policy, native compiler binaries and output digests. A cross-process lock and atomic publication protect concurrent builds. Receipts bind actual operand bytes, logical output words, image and ABI hashes, qualification, native libraries, model pin and the model-service source. Instruction totals count executed words across simulator launches.

## Qualify the native dot

Use the pinned NPU model checkout, its Python environment with Torch, and a C compiler with OpenMP. The qualification directory must be fresh. The qualification utility tests the native integer dot against the original `rtl` numerical implementation. It exercises all FP8 product pairs, all BF16 seed words for multiple directed vectors, continuation, randomized matrices and further directed cases.

```sh
export NPU_MODEL_ROOT="$PINNED_NPU_MODEL_CHECKOUT"
export NPU_PYTHON="$NPU_MODEL_VENV/bin/python"
export ATLAS_CHECKER_QUALIFICATION="$RUN/qualification"
"$NPU_PYTHON" "$ATLAS_OOT/python/atlas_mlir/exactness/qualify.py" \
    --model-root "$NPU_MODEL_ROOT" --model-pin b97b2f5a97e432141c4ef8504bec396651d77a8f \
    --out "$ATLAS_CHECKER_QUALIFICATION" --cache "$RUN/qualified-build"
```

With Merlin, model2MLIR and the Atlas OOT Python package in the frontend environment, set `MERLIN_OOT_DESIGN` to the selected Atlas spec and run the acceptance tests.

```sh
export MERLIN_OOT_DESIGN="$MERLIN/examples/designs/atlas/spec"
"$FRONTEND_PYTHON" -m pytest -q "$ATLAS_OOT/tests/test_model_executor.py"
```

The service decodes the actual machine words, checks byte-for-byte re-encoding, and executes each instruction through the pinned functional simulator. It batches independent memory/register states with PyTorch and calls the qualified dot through an OpenMP wrapper. Tests compare every BF16 word against an independent integer model for a rectangular product and a multi-image reduction, including a nonzero seed preserved across a zero continuation row. The resulting evidence establishes the tested functional outputs. RTL timing, cycles and silicon measurements require separate experiments.
