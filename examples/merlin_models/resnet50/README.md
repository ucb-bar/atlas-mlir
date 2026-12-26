# ResNet-50 v1.5 full forward

Start with a validated model2MLIR FP32 bundle for pretrained torchvision ResNet-50 v1.5, including its input image and ImageNet1K V2 weights. The experiment produces the complete batch-one classifier output.

## Executable program

The `program` command uses the shared OOT mixed compiler to write `mixed/program.json` and `mixed/program.mlir`. It reloads that program and executes its ordered host and Atlas regions. The top-level `program.mlir` links to the same emitted graph. The emitted module contains the entire host SSA graph, its parameters and return signature, and typed external call declarations. Convolution appears in the source as a zero-initialized matrix multiplication of weights by unfolded image patches. The classifier uses a product with transposed weights. The lowering checks the multiplication maps, scalar arithmetic, SSA edges and initialization before substituting an Atlas call. The kind of the captured ATen operator determines the physical orientation.

The OOT checks the design-derived mapping and quantizer against its admitted schemes and writes the active contract to `recipe.json`. Each Atlas call computes the pinned Atlas-TorchAO `reference_hw` scale and FP8 codes on the live full operands. The OOT model executor partitions the entire operation, compiles or loads the requisite typed tile images, executes their decoded instructions in penguin-perfmodel (rtl-numerics) and returns BF16 words. The host restores the two power-of-two scales. The original program feeds that value into the remaining reshape, pooling, bias, normalization, residual or classifier operations.

For inference batch normalization the program recovers the captured ATen call from its arithmetic and indexing maps. It verifies the per-channel expression `(x - mean) * rsqrt(var + eps) * gain + bias`, then executes the source ATen CPU kernel in the channels-last layout produced by Atlas-TorchAO Conv2d. This preserves the reference profile's floating-point rounding. Evaluating each scalar expression individually changed FP8 inputs on the test image and produced differences up to 0.125 in the classifier logits. All remaining host operations run through Merlin's typed tensor interpreter.

## Reproduce

Use the model2MLIR capture environment, the Merlin Python package and the Atlas OOT Python sources. Set `ATLAS_MODEL_CHECKER_PYTHON` to the model interpreter and `ATLAS_PENGUIN_ROOT` to the clean penguin-perfmodel checkout at `PENGUIN_PIN`, built with `--features rtl-numerics`. Set `ATEN_CPU_CAPABILITY=default` before importing PyTorch for this capture. Use fresh output directories.

```sh
export ATEN_CPU_CAPABILITY=default
runner="$ATLAS_OOT/examples/merlin_models/resnet50/run.py"
python "$runner" reference --bundle "$RESNET_BUNDLE" --exporter "$ATLAS_TORCHAO_ROOT" --out "$RUN/reference"
python "$runner" device --bundle "$RESNET_BUNDLE" --exporter "$ATLAS_TORCHAO_ROOT" \
    --spec "$MERLIN/examples/designs/atlas/spec" --cache "$COMPILED_IMAGES" --out "$RUN/model"
python "$runner" compare --reference "$RUN/reference" --device "$RUN/model" --out "$RUN/comparison.json"
python "$runner" program --bundle "$RESNET_BUNDLE" --exporter "$ATLAS_TORCHAO_ROOT" \
    --spec "$MERLIN/examples/designs/atlas/spec" --cache "$COMPILED_IMAGES" --out "$RUN/mlir_program"
python "$runner" check-program --program "$RUN/mlir_program" --reference "$RUN/reference" \
    --device "$RUN/model" --out "$RUN/mlir_program/check.json"
```

The reference rebuilds the source torchvision model, verifies its unquantized logits against the original capture, and runs the authenticated Atlas-TorchAO IPT accumulator. The second forward supplies live NPU results to those same upstream wrappers. These independent runs expose the host layout and all 54 logical operands at the source-profile boundary.

Open `mlir_program/program.mlir` for the complete runnable graph. The ordered `calls` in `program.json` link each external call to its original source op index, emitted symbol and physical execution index. The indexed entry in `execution.json` gives the compiled image directories, instruction counts, program digests, operand and output digests, launch counts, model cycles, and the penguin revision and binary digest. `logits.npy` holds the 1,000 final FP32 logits. `check.json` requires exact equal outputs against the independent reference and exact scale exponents, FP8 codes and BF16 words against the upstream wrapper device run. The separate `comparison.json` checks all 54 wrapper layer outputs against the independent reference.

This is numerical execution on a functional instruction simulator for a single image. The historical Atlas experiment also fed live accelerator projections into the host graph. [Earlier host-graph execution methodology](https://github.com/ucb-bar/atlas-mlir/blob/6df8ba97/docs/resnet-full-host.md)
