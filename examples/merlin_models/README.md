# Full-model Atlas execution

Each example executes a complete pretrained workload on one captured input. Live model values flow through every phase, including the inter-layer state, KV cache or denoising loop. The host executes the partition's remaining operations. Atlas contractions run emitted machine images on the pinned penguin-perfmodel reference, built with its RTL numerics, one launch per image and output tile (`tools/run_model_images.py`).

| Workload | Computation | Source and independent check |
|---|---|---|
| [TinyLlama](tiny_llama/) | All 22 layers, a 32-token prefill and one teacher-forced decode token | The original BF16 checkpoint and the upstream model47 reference produce the comparison logits and full KV cache for both phases. |
| [SmolVLA](smolvla/) | Complete visual-language prefix, ten denoising steps and action decode | The original policy receives the captured observation and noise. The comparison includes intermediate activations, flow and dataset-domain actions. |
| [ResNet-50 v1.5](resnet50/) | A full 224×224 classifier forward through all residual stages and the FC layer | A separate torchvision model executes the source Atlas-TorchAO accumulation profile. The comparison covers every contracted layer and all ImageNet logits. |

The captured native phase programs, model2MLIR, compiled host/device regions, machine code and output receipts are available beneath `out/merlin-full-model` in the OOT worktree. Its `index.json` links the executed artifacts and records the simulator revision, the compiled image digests, launch counts and instruction counts. Source graphs for the language and policy models retain the association between the original Torch operator and each typed Atlas MLIR operation. The ResNet program contains a mixed host/device representation with all 54 accelerator sites.

After generating the three example outputs, set `ATLAS_PENGUIN_ROOT` to the clean penguin-perfmodel checkout that ran them. Run the following command in the OOT's frontend environment to check the source graph digests, machine images and ABIs, and compare complete tensors against the saved independent runs.

```sh
python examples/merlin_models/check_results.py out/merlin-full-model
```

The reference comparisons use the selected quantized arithmetic. Perplexity, dataset-level accuracy, robot task success, board timing and energy require separate experiments.


## Compile and replay an independent graph

`atlas_mlir_native.mixed.compile_mixed` compiles a phase into a directory, and `load_mixed` links and reloads it. Every workload uses the returned program's `run(inputs, executor)` method. Merlin assembles the returned operations into an ordered SSA graph, links them to the OOT’s host and device callables, and executes each linked region. Merlin carries live values across region boundaries and releases them after their last use. Atlas checks precision policy, binds source inputs, and implements accelerator calls. Its `program.json` contains the actual host/device schedule, source and target digests, operand slots, operation identities and returns. Reloading verifies the saved schedule against the linked input before execution.

The multi-phase examples also use `merlin.runtime.link_calls` to assemble the application. TinyLlama declares the prefill cache as an input to decode. SmolVLA carries its prefix KV values into every denoiser call and passes each Euler update into the next step. The workload supplies the cache-update and Euler arithmetic, and Merlin evaluates the declared dataflow. ResNet needs one phase.

For floating model2MLIR, the default policy runs the source math on the host. Supplying the target's admitted numerical recipe authorizes quantization of zero-initialized rank-two FP32 matrix products recognized from their reduction and indexing maps. The host uses the tensor evaluator for the remaining IR and retains the source-profile batch-normalization evaluation order for its checked channels-last pattern. For native exports, the importer carries both quantizer results and the original FX identities into typed MLIR. The compiler binds admitted native product operations to Atlas, compiles contiguous ATen host regions as Torch GraphModules and keeps the scale observations on the host. A separate verified host-only PT2/MLIR phase can use the same interface.

```python
from atlas_mlir_native.mixed import compile_mixed, load_mixed
from atlas_mlir_native.mxu1_capture import recipe

compile_mixed(source_mlir, output, design=executor.design, recipe=recipe(executor.design))
program = load_mixed(source_mlir, output)
result, evidence = program.run(arguments, executor)
```

For a model2MLIR bundle, pass its directory and select the phase with
`compile_mixed(bundle_dir, output, design=executor.design, program="forward")`.
Reload with `load_mixed(bundle_dir, output)` and pass only user inputs to
`run`. The compiler checks the bundle and binds lifted tensors in MLIR
argument order. This entry point accepts fp32 and as-authored bundles with
no capture recipe.

Use the same configured Python and functional model as the workload runs. The independent example compiles one matrix product and bias twice, first on the host and then with an authorized device product. It reloads both programs, executes the live matrices, compares the complete result and saves both placements and readbacks.

```sh
python examples/merlin_models/mixed_example.py --spec "$merlin/examples/designs/atlas/spec" \
  --cache "$image_cache" --out "$out/anonymous"
```

Compiled regions link against the referenced source PT2 and model2MLIR artifacts for parameters and host operations. Accepted native calls and static-shape linalg host operations are bounded by the target ABI and host runtime. The examples retain responsibility for input preparation, cache and denoising-loop state, and independent comparisons.
