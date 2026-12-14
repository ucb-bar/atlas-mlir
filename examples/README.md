# Export examples

Each `export_*.py` script writes an atlas-torchao bundle for one small model. `atlascc deploy` is the front door for all of them. It captures the bundle with model2MLIR and runs every Atlas launch in penguin-perfmodel. For now atlas-mlir still places the authored regions with its own temporary plan, and Merlin orders and links them. It packages the result only after a bit-exact match against the exported device arithmetic and a one-byte input mutation that changes the output. The [deployment guide](../docs/deployment.md) and the [exactness checker README](../python/atlas_mlir/exactness/README.md) describe the compiler environment and the penguin-perfmodel checkout it needs.

## Setup

These steps go from an empty folder to the three EXACT runs.

1. Clone atlascc and follow its README Setup, `./setup.sh` and then `source ./activate`. During review, the checkout that pins this atlas-mlir is [`wip/atlas-contracts` on reed-nicolas/atlascc-fork](https://github.com/reed-nicolas/atlascc-fork/tree/wip/atlas-contracts). `./setup.sh` installs this atlas-mlir, Merlin, and model2MLIR at atlascc's pins, builds `atlas-opt`, Spike, and penguin-perfmodel with its RTL numerics, and fetches the RISC-V tools.
2. From the atlascc checkout, export and deploy each example.

```sh
cd sources/atlas-mlir
export ATEN_CPU_CAPABILITY=default
python examples/export_two_mlp.py OUT1 && atlascc deploy OUT1 -o DEPLOY1
python examples/export_mlp_cumsum_mlp.py OUT2 && atlascc deploy OUT2 -o DEPLOY2
python examples/export_llama_attention.py OUT3 && atlascc deploy OUT3 -o DEPLOY3
```

`DEPLOY/compiled/mixed/program.json` lists every op with its target and the device and host regions in order. `DEPLOY/check.json` records the EXACT and MISMATCH runs, launches, and image loads.

The numbers below were measured with this atlas-mlir, Merlin f5e8baf87, model2MLIR 3707392, penguin-perfmodel 6184baa, and atlas-torchao eea3fae. EXACT compares the penguin-perfmodel run with the reference for the exported device arithmetic of the bundle the script exports. `export_mlp_cumsum_mlp.py` draws its weights and inputs in float64 and casts them to BF16 once. On the host where these numbers were measured, its exports under Torch 2.10.0 and 2.11.0, each with `ATEN_CPU_CAPABILITY` set to `default`, `avx2`, and `avx512`, gave byte-identical `export/model.safetensors`, `export/policy.json`, `fx/fixtures.safetensors`, `fx/graph.txt`, and `fx/parity.json`. Manifests, other metadata, and `fx/model.pt2` can differ between exports.

Merlin's tutorials `examples/tutorials/04-fusion-and-dispatches.ipynb`, `08-host-device-ensamble.ipynb`, and `10-runtime-and-execution.ipynb` cover fusion and dispatches, assembling host and device regions, and running a session.

## Two MLPs with a host op between them

`export_mlp_cumsum_mlp.py` exports `relu(fc2(cumsum(relu(fc1(x)))))` with two BF16 `Linear(32, 32)` layers and FP8 weights. `cumsum` is a sequential scan that Atlas does not declare, so it stays on the host.

Atlas runs 6 ops, each in its own launch from 4 images. They are both activation quantizers, both linears, and both ReLUs. The host runs the scan as one region of 11 ops. Merlin's `assemble_regions` and `link_regions` order the 7 regions. The run is EXACT, and the mutation gives MISMATCH.

Atlas still places these authored regions, not `merlin_iface.dispatch`, so each MLP is 3 launches: its activation quantizer, its linear, and its ReLU.

## Llama attention layer

`export_llama_attention.py` exports one `LlamaAttention` layer of TinyLlama's architecture at reduced width (hidden 128, 2 heads of 64, sequence 64, no grouped KV heads), with RoPE tables and a causal mask as inputs. Atlas fuses the QK scale into QK only when it is 0.125, and admits only this rotary width, 64 ([limits](../docs/design.md)).

Atlas runs 34 ops in 51 launches. They are 8 activation quantizers, the 4 projections, QK with its scale, the mask add, PV, 5 permutes, 12 RoPE ops (4 multiplies, 2 slices, 2 negations, 2 concatenations, and 2 adds), and 2 casts. The host runs the 15 FP32 softmax ops in one region. The run is EXACT, and the mutation gives MISMATCH.

## Frozen Linear through Merlin and TorchAO

The optional Linear example starts with fresh BF16 weights. atlascc's setup installs TorchAO 0.17.0. Use the same Merlin spec for export and deployment.

```sh
python examples/export_torchao_linear.py "$MERLIN_OOT_DESIGN" out/linear
atlascc deploy out/linear -o out/linear-deploy
```

Merlin's `build_quantizer` takes an evaluation model with named CPU BF16 Linear layers and calibration samples. For the anchored mapping it returns a TorchAO module configuration. With a logical operand pair and no model, the existing matmul rule still applies.

The frontend uses the mapping's output tile width for weight panels and the numerical policy's finite E4M3 range and exponent limits. The frontend chooses the reference absolute-maximum rule, one exponent per panel over all K, repeated for each output row, and one static activation exponent per layer. It checks the TorchAO encoding against the exporter before capture. The graph carries weight codes and exponents as buffers and keeps both outputs of the live activation quantizer.

This frontend limits each activation and weight exponent sum to `[-100, 95]` so that [MXU1 readouts](../docs/already-quantized-k32-domain.md) stay finite and normal or zero after scaling.

If a bundle contains any multi-panel layers, the pinned atlas-torchao verifier requires at least one of them to use distinct exponents across its panels. It rejects a bundle where every such layer has a uniform exponent, even when calibration gives that result. The example multiplies the second panel's weights by four to exercise two distinct exponents.

The original export examples keep their calibrated recipes. This example uses their native FP8 intake, Merlin preparation and tile lowering, and Atlas images. Exactness is measured against MXU1 model 47 and the truncating BF16 bias add. The framework FX output can differ.
