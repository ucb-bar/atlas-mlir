# Run one captured model section

`tools/model_section.py` takes a model2MLIR FP32 capture bundle, an application phase
from the Atlas `app.py`, and the Atlas spec directory. It selects the first
zero-initialized two-dimensional FP32 matrix product whose operands include a
runtime input and an immutable parameter on opposite sides. It checks the
indexing maps and scalar multiply-add body. Source order fixes the selection
before quantization. The runner follows SSA dependencies to reconstruct the operands
from the captured weights and phase inputs.

| Model2MLIR workload | Atlas phase | Captured operation | Parent M × K × N |
| --- | --- | --- | --- |
| TinyLlama (`tiny_llama`) | `prefill` | First decoder block, self-attention Q projection | 32 × 2048 × 2048 |
| SmolVLA (`smolvla`) | `denoise` | Action input projection, before bias | 50 × 32 × 720 |
| SmolVLA (`smolvla`) | `prefix` | Vision encoder patch embedding, before bias | 768 × 768 × 1024 |
| ResNet-50 (`resnet50_v1_5`) | `forward` | First convolution in its captured im2col form | 64 × 147 × 12544 |

For the convolution, model2MLIR emits weight × image columns. The runner uses
`(W @ X).T = X.T @ W.T` to place image values on the activation input. Each
output still traverses its source K indices in order. The receipt records the
transpose and the selected rectangle in the original matrix.

## Run

Use a frontend Python with the versions from the model2MLIR checkout and TorchAO.
Use a separate interpreter with NumPy for the section check (`--model-python`).
Set `ATLAS_TORCHAO_ROOT` to the checkout containing the upstream quantizer and
integer-dot reference at commit `6400f1258dadc7c14ce623320062adda42cd826f`.
The check runs the compiled section in penguin-perfmodel, whose clean checkout at
the pin (`python/atlas_mlir/exactness/penguin_model.py`) `--model-root` names. Build the OOT native tools in
`build/bin` or set `ATLAS_OOT_BIN_DIR` to their directory.

```sh
export PYTHONPATH="$MERLIN/src:$MODEL2MLIR:$ATLAS_OOT/python"
export ATLAS_TORCHAO_ROOT=/path/to/atlas-torchao
"$FRONTEND_PYTHON" "$ATLAS_OOT/tools/model_section.py" \
  --spec "$MERLIN/examples/designs/atlas/spec" \
  --bundle "$CAPTURES/tiny_llama/fp32" --phase prefill --full-reduction \
  --model-python "$CHECKER_PYTHON" --model-root "$ATLAS_PENGUIN_ROOT" \
  --out "$ATLAS_OOT/out/tiny-prefill"
```

Choose the other workload and phase from the table to run the corresponding
section. The output directory must be empty. Without `--full-reduction`, the
runner takes a single 32 × 32 × 32 panel and estimates activation/weight scale
from just those two bounded inputs. With the flag, the runner observes both
complete live parent operands, slices one output tile, and includes its entire K
reduction. Zeros pad the final K panel if needed. The selected model47 recipe
carries the preceding BF16 partial to each subsequent tile. The selected weight
and activation exponents remain fixed throughout that reduction.

For the unconditioned native-BF16 TinyLlama experiment, capture the live
activation at the first Q projection using the same prefill tokens as the
parent bundle. The example stops the checkpoint forward pass at the projection.
It saves real BF16 PyTorch and model2MLIR Q exports. Its FP32 sampling bundle
widens those same BF16 activation and weight values exactly.

```sh
"$FRONTEND_PYTHON" "$ATLAS_OOT/examples/merlin_model_sections/tiny_llama_q.py" \
  --checkpoint "$TINYLLAMA_HF_SNAPSHOT" --parent "$CAPTURES/tiny_llama/fp32" \
  --out "$ATLAS_OOT/out/merlin-checkpoint-sources/tiny_llama"
```

Use that output as the `--bundle` for a `prefill --full-reduction` run. The
source includes the real checkpoint embedding and first input RMSNorm. Query
rotary embedding and attention occur later in the decoder. The ordinary
model2MLIR TinyLlama capture runs in FP32 and applies its configured channel
conditioning. Disabling conditioning gives the original weights, while FP32
and BF16 RMSNorm still produce different inputs to the Q projection.

## Read the results

- `source.json` identifies the original function, ATen site, module, live input
  dependencies, source-file hashes and index ranges. For a full reduction it also
  records the selected FP32 result of the parent MLIR operation by hash. The
  runner checks that result against an independent FP64 dot using the FP32
  forward-error bound.
- `capture/` contains the actual quantizer and contracting PyTorch exports
  (`.pt2`), their model2MLIR translations, typed operand bytes, the numerical
  recipe and the independent exporter/oracle check. The quantizer accepts
  logical activation × weight inputs. Its physical result stores weight rows as
  N × K.
- `bundle/` is the model2MLIR program submitted to Merlin. Its manifest links
  to the capture artifacts by digest. Safetensors store its logical FP8 operands
  and BF16 result with their original bit patterns and dtype tags.
- `lowered/panel/` contains Merlin's placement decision, typed `merlin_iface.tile`
  operations and the OOT compile context. `compiled/` contains the actual
  dialect, virtual, machine and LLVM stages, the declared physical ABI and the
  binary device image.
- `model/` contains evidence from executing independently decoded instruction words in
  `runtime.json`, readback bytes and a check of every result word and the other
  declared input/guard bytes. `section.json` links the evidence and reports
  host-restored output error against the original unquantized panel. These
  section measurements do not set quality tolerances for a whole model.

## Replay from the migration workspace

The experiment used full-depth, pretrained model2MLIR captures already present
in the task. ResNet used its seeded synthetic image. TinyLlama used its seeded
prefill token sequence, and SmolVLA used its recorded phase inputs. Under the
upstream `reference_hw` profile, both the FP32 action projection and the BF16
vision patch projection are eligible. The supplemental exporter wrapper checks
cover bias where the layer has one and its declared output dtype. The device
image computes the matrix product. `out/merlin-full-k-wrapper-checks/` holds
the independent wrapper receipts; the private checkpoint weights stay outside
the source repository. The original bundle manifests use `m2m.bundle.v1`. Merlin commit
`7a098dcad` changed just the schema discriminator in the frontend bundle
reader. The experiment staged current manifests and hardlinked their tensors and
IR files. The normal validation gate checks every recorded hash. Existing
schema-compatible staged inputs are under `$TMPDIR/model-sections-work/captures`.
This command rebuilds them from the original captures in an empty destination.

```sh
"$FRONTEND_PYTHON" - "$TMPDIR/m2m-frontend/full" "$CAPTURES" <<'PY'
import hashlib, json, os, pathlib, sys
source, dest = map(pathlib.Path, sys.argv[1:])
for name in ("tiny_llama", "smolvla", "resnet50_v1_5"):
    old, new = source/name/"fp32", dest/name/"fp32"
    new.mkdir(parents=True, exist_ok=False)
    original = (old/"bundle.json").read_bytes()
    body = json.loads(original)
    assert body["schema"] == "m2m.bundle.v1"
    for path in old.rglob("*"):
        relative = path.relative_to(old)
        if relative == pathlib.Path("bundle.json"):
            continue
        if path.is_dir():
            (new/relative).mkdir(exist_ok=True)
        else:
            os.link(path, new/relative)
    body["schema"] = "m2m.bundle"
    (new/"bundle.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(name, hashlib.sha256(original).hexdigest(),
          hashlib.sha256((new/"bundle.json").read_bytes()).hexdigest())
PY
```

The two directories must be on the same filesystem for hardlinking.
