# SmolVLA full action chunk

This example runs the pretrained policy on a prepared camera frame, language tokens, normalized joint state, and fixed initial noise. It returns the entire action chunk in both normalized and dataset coordinates. The integration uses the pinned Atlas-TorchAO `reference_hw` profile with dynamic power-of-two scales, an integer IPT dot product, and BF16 feedback between 32-element reductions. Atlas handles linear layers, patch convolution, and attention QK and PV products. The host applies the profile's own activation encoders, exponent restoration, bias, normalization, softmax, KV routing, and Euler updates.

The source frame comes from LeRobot's ALOHA simulated insertion dataset. Its preprocessing adopted the dataset's 14-coordinate feature definition. The checkpoint has a 32-coordinate internal flow and a default six-coordinate robot interface. The example follows the observation's documented feature adaptation, uses all ten checkpoint denoising steps, and passes the result through LeRobot's 14-coordinate unpadding and inverse MEAN_STD transformation.

## Source and execution

- `run_smolvla.py` loads the actual checkpoint using the original exporter's policy loader. In `reference` mode the exporter's integer PyTorch IPT implements every contraction. In `device` mode the same wrapped model sends the complete live operands to the compiled physical instruction simulator. Every source call also checks one complete reduction with the independent exporter arithmetic. The inactive language-model vocabulary head remains in the policy inventory.
- `capture.py` emits the exporter's weight and scale archive plus two strict native FP8 PyTorch exports. It reads prefix arguments from the validated model2MLIR bundle and compares them with the observation. The first verification case uses the original frame. The second mirrors that same frame for graph verification only. The prefix emits the post-RoPE K and V of all 16 layers. The denoiser consumes those tensors, the current flow state and the timestep.
- `action_decode.py` captures the host action readout into PyTorch and model2MLIR and verifies it against the original policy. Its dataset statistics are bound to the observation's manifest.
- `run_graph.py` compiles, reloads and executes the shared mixed host/device program for each phase. The action decoder compiles as a host region. Each quantizer or device call has an ordered source identity, tensor types and literal arguments. Each new Euler step consumes the computed flow and the prefix graph's live KV outputs. Per-step velocity, final flow and actions are checked against the original quantized policy's device run.
- `check.py` independently walks the three original model2MLIR programs. It joins each mathematical product region to its original ATen operator, shapes, source module where present, runtime order, and range in the physical execution ledger. The FP32 model2MLIR action program returns the padded flow. The numerical profile and dataset-specific postprocessing are represented in the native phase directory. When the compiled phase receipt is present, it also cross-checks both physical FP8 operand hashes and the raw BF16 output hash for every surviving contraction, recording any prefix-only products omitted by the KV-producing graph. Supplying the independent reference enforces bit-exact full-tensor outputs at each source contraction.

The host executes the PyTorch regions linked in the persisted mixed program. The OOT compiler emits the device images via model2MLIR, Merlin tile admission, and Atlas virtual, machine, and LLVM lowering. The receipts report functional instruction counts. The example assumes a local checkpoint and attributed observation available to the operator.

## Reproduce

Set `HF_HOME` to the offline cache containing both the SmolVLA checkpoint and its SmolVLM backbone. Set `CHECKPOINT` to the local SmolVLA snapshot, `BUNDLE` to the full three-phase model2MLIR bundle, `DATASET` to the attributed ALOHA dataset, `OBS` to its prepared NPZ, and `PROVENANCE` to the neighboring provenance JSON. The tested policy environment used PyTorch 2.10.0, LeRobot 0.6.1, transformers 5.5.4, and NumPy 2.2.6. It used automatic CPU capability detection, four host PyTorch threads, and the exporter’s optional integer TorchInductor implementation for the independent reference. Install xDSL 0.80.0 with its distribution metadata and dependencies in the interpreter that runs the policy and the graph replay (`python -m pip install xdsl==0.80.0`). The compiler hashes the installed distribution version when it builds or selects the device image cache. Expose the model2MLIR, Merlin, and OOT Python sources on this interpreter’s path. Set `ATLAS_TORCHAO_ROOT` to the complete upstream exporter checkout at `6400f1258dadc7c14ce623320062adda42cd826f`. Normal imports only require the Python source tree for the `torch` reference. The source capture and physical execution use the NPU environment documented for the model executor.

```bash
scripts="$ATLAS_OOT/examples/merlin_models/smolvla"
spec="$MERLIN/examples/designs/atlas/spec"
source_inputs=(--checkpoint "$CHECKPOINT" --exporter "$ATLAS_TORCHAO_ROOT" --observation "$OBS")
observation_inputs=(--input-provenance "$PROVENANCE" --dataset "$DATASET")
for mode in bf16 reference device; do
  ATLAS_ACCUM_COMPILE=$([[ "$mode" == reference ]] && echo 1 || echo 0) \
    python "$scripts/run_smolvla.py" --mode "$mode" "${source_inputs[@]}" "${observation_inputs[@]}" \
    --spec "$spec" --cache "$COMPILED_IMAGES" --output "$RUN/$mode"
done
for stage in weights prefix denoise; do
  python "$scripts/capture.py" "$stage" "${source_inputs[@]}" --bundle "$BUNDLE" --out "$RUN/graphs"
done
for stage in prefix denoise; do
  python "$ATLAS_OOT/tools/import_atlas_phase.py" "$RUN/graphs/$stage" --out "$RUN/graphs/$stage/model2mlir"
done
python "$scripts/action_decode.py" --stats "$DATASET/meta/stats.json" --input-provenance "$PROVENANCE" \
  --eager "$RUN/device" --out "$RUN/graphs/action_decode"
python "$scripts/run_graph.py" --exporter "$ATLAS_TORCHAO_ROOT" --graphs "$RUN/graphs" --bundle "$BUNDLE" \
  --eager-device "$RUN/device" --observation "$OBS" --stats "$DATASET/meta/stats.json" \
  --spec "$spec" --cache "$COMPILED_IMAGES" --output "$RUN/compiled_phases"
python "$scripts/check.py" --bundle "$BUNDLE" --runs "$RUN" --reference "$RUN/reference" --compiled "$RUN/compiled_phases/result.json" \
  --stats "$DATASET/meta/stats.json" --input-provenance "$PROVENANCE" --out "$RUN/comparison.json"
```

Open `graphs/{prefix,denoise}/model2mlir/model.mlir` and `graphs/action_decode/model.mlir` for the phase programs. `compiled_phases/result.json` records the host op census, ordered device calls, live state hashes and physical instruction receipts. The per-phase `compiled_phases/mixed/<phase>/program.json` files list live SSA boundaries and host/device ownership. The referenced compiled image directories include native machine and LLVM MLIR, emitted words and the DMA interface. `comparison.json` records the source product regions, physical dispatch offsets and comparison with independent integer arithmetic. The check replays the images referenced by the eager device receipt to count their instructions, so leave the image cache in its place. `actions.safetensors` contains `flow`, `policy_actions`, and `dataset_actions`.

The upstream numerical policy, module eligibility and FX boundaries come from the authenticated Atlas-TorchAO source tree. [Original policy loader](https://github.com/ucb-ee290c/atlas-torchao/blob/6400f1258dadc7c14ce623320062adda42cd826f/src/eval_policy.py) · [Exporter source boundaries](https://github.com/ucb-ee290c/atlas-torchao/blob/6400f1258dadc7c14ce623320062adda42cd826f/src/exporter/fx_export.py) · [Original integer MXU reference](https://github.com/ucb-ee290c/atlas-torchao/blob/6400f1258dadc7c14ce623320062adda42cd826f/src/mxu/accum_torch.py).
