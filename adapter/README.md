# Atlas FP8 quantization adapter

This provides the `atlas_fp8` entry point for model2MLIR's quantization adapters. It reads the quantized model from [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao) as it is: FP8 codes, exponents, and ordinary parameters. It checks that they match the source and passes them to capture without calibration, conversion, or recoding.

The [Atlas wheel](../docs/merlin-oot.md) ships the adapter with the `oot` compiler stack. Install only one copy. `atlas_mlir.provenance.unique_plugins` rejects duplicate entries and checks that atlas-mlir owns the adapter.

This is a provisional home. It may move permanently next to the quantization code in atlas-torchao. [tests/test_adapter.py](tests/test_adapter.py) covers source and parameter identity, immutable code and exponent handling, capture integration, and fail-closed refusals for mutated inputs. The decoder attention test also needs `transformers` installed.
