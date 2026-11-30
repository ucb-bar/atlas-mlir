# Full-model Atlas execution

Each example executes a complete pretrained workload on one captured input. Live model values flow through every phase, including the inter-layer state, KV cache or denoising loop. The host executes the partition's remaining operations. Atlas contractions run emitted machine images on the pinned functional NPU model, with a qualified integer implementation of its MXU1 K32 operation.

| Workload | Computation | Source and independent check |
|---|---|---|
| [TinyLlama](tiny_llama/) | All 22 layers, a 32-token prefill and one teacher-forced decode token | The original BF16 checkpoint and the upstream model47 reference produce the comparison logits and full KV cache for both phases. |
| [SmolVLA](smolvla/) | Complete visual-language prefix, ten denoising steps and action decode | The original policy receives the captured observation and noise. The comparison includes intermediate activations, flow and dataset-domain actions. |
| [ResNet-50 v1.5](resnet50/) | A full 224×224 classifier forward through all residual stages and the FC layer | A separate torchvision model executes the source Atlas-TorchAO accumulation profile. The comparison covers every contracted layer and all ImageNet logits. |

The captured native phase programs, parsed model2MLIR, device operands, machine code and output receipts are available beneath `out/merlin-full-model` in the OOT worktree. Its `index.json` links the executed artifacts and records the simulator revision, the compiled image digests, launch counts and instruction counts. Source graphs for the language and policy models retain the association between the original Torch operator and each typed Atlas MLIR operation. The ResNet program contains a mixed host/device representation with all 54 accelerator sites.

After generating the three example outputs, copy the simulator arithmetic qualification record into the experiment root as `qualification.json`. Run the following command in the OOT's frontend environment to check the source graph digests, machine images and ABIs, and compare complete tensors against the saved independent runs.

```sh
python examples/merlin_models/check_results.py out/merlin-full-model
```

The reference comparisons use the selected quantized arithmetic. Perplexity, dataset-level accuracy, robot task success, board timing and energy require separate experiments.
