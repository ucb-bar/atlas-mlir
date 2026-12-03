# TinyLlama causal inference

This example runs all decoder layers of the original BF16 TinyLlama checkpoint. The model2MLIR workload supplies a 32-token prompt and a single teacher-forced decode token at position 32 in a 64-slot cache. Decode consumes the K/V values produced during the current prefill. The exporter keeps the embedding table, final normalization and LM head in BF16.

The atlas-torchao reference profile selects seven linear layers and two attention contractions per decoder layer. It observes both operands of each linear over the entire parent tensor. Attention uses an exponent per batch and head. The host runs the exporter's E4M3 quantizer, applies the signed power-of-two scale after each device readout, and executes ATen operations such as RoPE, softmax, SiLU and residual addition. The OOT matrix executor compiles reset and accumulate tiles through model2MLIR, Merlin and the Atlas compiler. It applies the machine images to current activation and weight bytes on the functional NPU model.

The reference starts separately from the original BF16 checkpoint. It uses the exporter's RefQuantLinear and patched attention, with its integer IPT implementation configured for the model47 short-sum conversion. The run compares the BF16 bits of 32,000 logits and the complete 44-tensor K/V cache after each phase. The generated file `execution/run.json` includes the source digests, per-phase host operation counts, every dispatched graph site, the image execution records and both comparisons.

`compose_native.py` takes the two verified phase captures and produces one typed program with a shared parameter set. It binds the decode cache arguments to the prefill graph's results, inserts the static cache writes, and takes the teacher-forced tokens from the authenticated model2MLIR bundle. It publishes both phases' logits and complete caches so the resulting program can be checked against the same two reference checkpoints.

```sh
python examples/merlin_models/tiny_llama/compose_native.py "$out" "$out/native-session"
```

## Replay

Select the atlas-torchao source revision `6400f1258dadc7c14ce623320062adda42cd826f`, the TinyLlama-1.1B-Chat-v1.0 checkpoint revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`, the source and simulator environments, and an empty output directory. The following commands use the model2MLIR Python environment. Set `ATLAS_MODEL_CHECKER_PYTHON`, `NPU_MODEL_ROOT` and `ATLAS_CHECKER_QUALIFICATION` to the Python interpreter, source tree and passing qualification receipt of the pinned Atlas model. Point `ATLAS_TORCHAO_ROOT` at the source checkout and `PYTHONPATH` at its `src` directory, the OOT `python` directory, model2MLIR and Merlin `src`.

Native checkpoint exactness requires the CPU reduction fixes in model2MLIR
`a16e07f0e09c14606203f07dbc38e31a9b12cec7` and its qualified source profile:
PyTorch 2.10, DEFAULT x86 kernels, one thread, and the qualified oneDNN AVX512
BF16 matrix-vector kernel. Keep this environment for import **and** composition;
composition independently reimports the complete source. The import flag below
refuses unsupported environments instead of silently selecting a different
summation order. Four-thread import can differ at the first RMSNorm even when
the installed model2MLIR revision contains the fix.

```sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
model=$atlas_oot/examples/merlin_models/tiny_llama
python -m m2m.cli capture "$model2mlir/workloads/tiny_llama" --format fp32 \
  --out "$out/model2mlir" --set conditioning.split_ratio=0 \
  --set 'conditioning.smooth_groups=[]' --set conditioning.width_buckets=0
python "$ATLAS_TORCHAO_ROOT/src/eval.py" --model "$checkpoint" --device cpu \
  --modes ref_conv --export-only --seqlen 32 --export-dir "$out/export"
for phase in prefill decode; do
  python "$model/capture.py" "$phase" --checkpoint "$checkpoint" \
    --export "$out/export" --bundle "$out/model2mlir" --out "$out/$phase"
  python "$atlas_oot/tools/import_atlas_phase.py" "$out/$phase" --out "$out/$phase/model2mlir" \
    --require-qualified-cpu
done
python "$model/checkpoint_oracle.py" --checkpoint "$checkpoint" \
  --bundle "$out/model2mlir" --out "$out/reference"
python "$model/run.py" --bundle "$out/model2mlir" --export "$out/export" \
  --prefill "$out/prefill" --decode "$out/decode" --reference "$out/reference" \
  --spec "$merlin/examples/designs/atlas/spec" --cache "$image_cache" --out "$out/execution"
```

The OOT compiles the native phase MLIR and linked host graph into one reloadable mixed SSA program per phase. Inspect `execution/mixed/prefill/program.json` and `execution/mixed/decode/program.json` for its region boundaries, placement and returns. It checks every executed Atlas node, tensor shape and dtype, result signature, and literal against that ordered plan. The FP32 model2MLIR bundle supplies the declared inputs, phase binding and unconditioned graph. The native BF16 Torch export supplies the executed host graph and quantized operator arguments. The exporter's `ref_conv` capture checks the stored graph against its framework-accumulation source on two inputs per phase. Device execution uses the independent model47 comparison described above. The single teacher-forced continuation measures numerical replay. Model-wide perplexity and board performance require separate experiments.


## Native deployment preparation

The captured phases include typed source MLIR and the saved PyTorch program.
Prepare either phase separately to inspect the typed SSA, ordered arguments,
region plan, and constant footprint.

```sh
python "$model/prepare_native.py" "$out" prefill "$out/native-prefill"
python "$model/prepare_native.py" "$out" decode "$out/native-decode"
python "$model/compile_host_regions.py" "$out/decode" --out "$out/rv64-decode"
```

For a composed native application, set `MERLIN_OOT_DESIGN` to the Atlas spec
and `ATLAS_F2_PMU_PLATFORM` to the staged TL100 `platform.json`. The following
command composes the graph and publishes host objects, device images, driver,
and memory layout in `native-f2/compiled/application`.

```sh
python "$model/compose_native.py" "$out" "$out/native-f2" --compile-f2
```

Application publication precedes the native numerical check and ELF link.

Use the same source directory to package the two-phase session with the shared
deployment checker and linker. The source directory must also contain the
independent checkpoint outputs from `checkpoint_oracle.py`.

```sh
python "$model/deploy_f2.py" "$out" "$out/tl100-kit"
```

The command publishes `tl100-kit/kit/chip.elf` after checking both the original
invocation and a one-byte input mutation. `tl100-kit/check.json` records the
functional replay and `tl100-kit/link.json` records the ELF validation.
