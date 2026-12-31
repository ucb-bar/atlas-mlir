# Results of the placed deployments

36 of the 37 test models pass. In penguin-perfmodel, the program must match the [Atlas reference](../python/atlas_mlir/exactness/README.md) byte for byte on every stored input, and a run with one input byte changed must give another output. The reference shares the simulator's vector arithmetic, and it can differ from PyTorch's saved outputs. A separate board runner ran these programs on the chip on every stored input, checked the output and the changed input in the same way, and timed them, at 500 MHz and 0.95 V with a memory link of 150 MHz, including the host's work. Every output was right in every run, but for `add_bias` at 0.95 V, so its row is at 1.0 V ([known limits](#known-limits)).

## Models and versions

The rows of the small models other than `add_bias` are of builds at `c75bcdb8` with Merlin `dc118b8ca`, and those of `decoder` and `dit_step` at `bc443c36` with Merlin `da02d4bc`, all with model2MLIR `64e3da155`. The `add_bias` row is of its own run at 1.0 V, built at `091cf424` with the same Merlin and model2MLIR. `gelu_tanh_after_bias` and all four inputs of `smolvla_denoise` are of the build at `4f4de9ba7` with Merlin `097c49266` and model2MLIR `dcfe12ae1`. All runs used penguin-perfmodel `6184baa9c`, atlas-torchao `eea3faeed`, and LLVM 23.1.2.

The chip ran the files of these builds. A rebuild at `091cf424` gives the same programs and host files for the small models other than `add_bias`.

Modeled cycles are no estimate of chip time. For the 31 small models other than `add_bias` they come to 0.076 s at 500 MHz, and the chip takes 0.40 s with the host's work and the memory link.

| Model | Launches | Modeled cycles | DMA load | DMA store | Calls | On Atlas | Chip, ms | Of peak | Of the roofline | Earlier compiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qlinear_silu` | 1 | 4,727 | 3,072 | 2,048 | 9 | 3 of 3 | 0.16 | 0.0202% | 24.1% | 0.73 |
| `qlinear_gelu_none` | 1 | 4,962 | 3,072 | 2,048 | 12 | 3 of 3 | 0.16 | 0.0200% | 23.9% | 0.74 |
| `qlinear_gelu_tanh` | 1 | 4,962 | 3,072 | 2,048 | 12 | 3 of 3 | 0.16 | 0.0201% | 24.0% | 0.75 |
| `two_mlp` | 1 | 7,159 | 4,224 | 2,048 | 10 | 6 of 6 | 0.18 | 0.0359% | 27.2% | 0.74 |
| `torchao_linear` | 1 | 7,545 | 4,224 | 4,096 | 7 | 2 of 2 | 0.24 | 0.0264% | 25.3% | 0.90 |
| `mlp_cumsum_mlp` | 1 | 37,710 | 6,272 | 2,048 | 426 | 7 of 7 | 0.26 | 0.0243% | 18.3% | 1.3 |
| `qlinear_k32` | 1 | 52,747 | 32,704 | 1,920 | 91 | 2 of 2 | 0.72 | 0.00418% | 42.1% | 5.5 |
| `rope` | 1 | 294,816 | 295,936 | 24,576 | 360 | 6 of 11 | 4.2 | 0.146% | 59.2% | 56.4 |
| `llama_attention` | 1 | 210,323 | 108,576 | 16,384 | 478 | 26 of 51 | 1.9 | 0.272% | 51.3% | 121 |
| `attention` | 1 | 210,431 | 108,576 | 16,384 | 478 | 26 of 51 | 1.9 | 0.270% | 50.9% | 121 |
| `modulate` | 1 | 323,654 | 313,344 | 24,576 | 352 | 5 of 5 | 4.8 | 0.128% | 51.6% | 42.1 |
| `add_residual` | 1 | 467,519 | 420,864 | 78,848 | 960 | 3 of 3 | 8.7 | 0.226% | 43.9% | 118 |
| `add_inputs` | 1 | 533,419 | 420,864 | 78,848 | 960 | 3 of 3 | 7.5 | 0.262% | 51.2% | 118 |
| `relu_after_residual` | 1 | 666,005 | 248,128 | 32 | 267 | 9 of 10 | 5.7 | 0.00715% | 7.8% | 21.9 |
| `qlinear` | 1 | 713,999 | 786,432 | 32,768 | 1,168 | 2 of 2 | 7.8 | 0.422% | 83.0% | 126 |
| `mul_scalar` | 1 | 1,001,688 | 1,013,760 | 92,160 | 1,980 | 3 of 3 | 12.5 | 0.345% | 69.0% | 296 |
| `gelu_tanh` | 1 | 1,075,687 | 1,077,248 | 98,304 | 1,744 | 3 of 3 | 12.9 | 0.190% | 71.6% | 162 |
| `gelu_tanh_input` | 1 | 1,137,674 | 1,180,672 | 24,576 | 1,696 | 3 of 3 | 13.4 | 0.184% | 69.3% | 121 |
| `quick_gelu` | 1 | 1,442,615 | 1,131,520 | 315,392 | 4,848 | 5 of 5 | 20.3 | 0.389% | 54.4% | 1,030 |
| `add_of_products` | 1 | 1,551,432 | 1,572,864 | 32,768 | 1,552 | 5 of 5 | 16.0 | 0.205% | 79.4% | 248 |
| `silu` | 1 | 1,668,395 | 1,581,824 | 204,800 | 3,886 | 3 of 3 | 21.0 | 0.343% | 64.9% | 381 |
| `relu` | 1 | 684,805 | 50,240 | 40,960 | 261 | 6 of 6 | 4.7 | 0.121% | 13.8% | 96.0 |
| `affine` | 1 | 696,214 | 58,432 | 40,960 | 281 | 7 of 7 | 4.7 | 0.119% | 13.6% | 105 |
| `relu_after_add` | 1 | 717,192 | 91,200 | 40,960 | 281 | 7 of 7 | 10.0 | 0.0560% | 6.4% | 102 |
| `mul_gate` | 1 | 1,810,924 | 1,786,624 | 204,800 | 3,246 | 3 of 3 | 27.9 | 0.258% | 54.6% | 387 |
| `silu_input` | 1 | 1,862,378 | 1,769,472 | 78,976 | 3,886 | 3 of 3 | 20.2 | 0.356% | 68.2% | 289 |
| `mul_inputs` | 1 | 2,026,189 | 2,031,616 | 78,976 | 3,246 | 3 of 3 | 24.6 | 0.293% | 62.8% | 300 |
| `qconv2d` | 1 | 1,972,655 | 164,928 | 40,960 | 297 | 5 of 5 | 10.6 | 0.0530% | 14.5% | 97.0 |
| `relu_after_affine` | 1 | 2,265,131 | 611,392 | 40,960 | 613 | 8 of 8 | 23.0 | 0.0245% | 6.7% | 161 |
| `maxpool` | 1 | 2,579,365 | 84,096 | 174,080 | 1,740 | 7 of 7 | 15.6 | 0.0502% | 10.3% | 543 |
| `add_bias` ([limit](#known-limits)) | 1 | 5,176,134 | 3,489,792 | 1,572,864 | 20,736 | 3 of 3 | 78.4 | 0.753% | 34.6% | 2,850 |
| `silu_after_cat` | 1 | 11,749,780 | 13,580,928 | 6,144 | 14,406 | 3 of 4 | 114 | 0.0117% | 95.1% | 793 |
| `gelu_tanh_after_bias` | 5 | 42,388,520 | 23,199,744 | 5,505,024 | 186,624 | 7 of 7 | 428 | 1.10% | 14.0% | not run |
| `decoder` | 3 | 44,738,877 | 45,751,392 | 623,648 | 97,046 | 40 of 65 | 410 | 0.675% | 86.3% | 12,500 |
| `dit_step` | 5 | 91,175,870 | 102,198,144 | 1,377,024 | 114,825 | 259 of 441 | 883 | 0.0595% | 90.6% | not run |
| `smolvla_denoise` | 69 | 201,464,947 | 171,297,280 | 44,922,368 | 340,640 | 671 of 1,198 | 2,290 | 0.235% | 36.1% | not run |

The columns before the times are of one run in penguin-perfmodel, and its cycles are modeled without the host. DMA is in bytes, calls are the placed tiles and lanes, and "On Atlas" counts the operations of the source model that run there. The host can still move data between them. The [earlier compiler](https://github.com/ucb-bar/atlas-mlir/pull/65) is atlas-mlir `5f8095ec8`, on the same chip at 500 MHz, 0.95 V, and the same link. All chip times are of the first input.

The two shares have the [definitions of `atlascc perf`](https://github.com/ucb-bar/atlascc/blob/8c7b1515562b98c58a2e588d65063da1d20b1339/docs/perf/METHODOLOGY.md#utilization-definitions) and are over the whole run on the chip, the host's work included. "Of peak" is `mfu`, the MACs of the model over what both matrix units could do in that time. "Of the roofline" is `roofline_efficiency`, that share over the largest one that the slowest unit allows any program. For every model here the slowest unit is the memory link, which every weight, input, and output must cross once. This limit is an estimate from DMA rates that we measured on this board. The chip has no counters for busy units, so for the share of peak while Atlas runs (`mfu_atlas`) the time that the host waits stands for Atlas' time. It is 0.705% for `decoder`, 0.0610% for `dit_step`, and 0.30% for `smolvla_denoise`.

On Atlas, the matrix unit MXU1 runs the matrix products and convolutions, the VPU the elementwise operations, reductions, softmax, and packs to FP8, and the transpose unit the transposes. In the 32 small models these are 45, 114, and 2 operations, and 22 more only move data. By penguin-perfmodel's counters of the builds at `def3fa303`, DMA was busy in 64% of their modeled cycles, MXU1 in 8.9%, and the VPU in 2.3%. Units can be busy at the same time. Every operation of these models that computes runs on Atlas. The 57 others only name, move, or cast data.

## Known limits

- `tinyllama` has no result at this commit yet. A plain PyTorch run of its export does not give the saved outputs. It does not for three of the four inputs of `smolvla_denoise` either, and their saved outputs were recorded again on our machine from the unchanged model. `tinyllama` matches the Atlas reference in simulation on both inputs as 23 programs in order, built at [`a3f5510f3`](https://github.com/reed-nicolas/atlas-mlir/commit/a3f5510f3fabef9a4f2bf8b2397b2b3f9e82f76e), each started from the state that the reference has at its place. Its weights take 1,051 MiB, where the board's design declares 1,024 MiB of memory.
- `deploy` refuses a host region that needs a BF16 helper of LLVM that is not verified, for example for a direct conversion of an integer or FP64 to BF16, or for `math.exp` on BF16 itself. And `mlir-opt` 23.1.2 can crash when two results of a program share one buffer. No model of the table meets either.
- `deploy` refuses an export whose saved outputs PyTorch does not repeat on this host, which can happen between processors. For an export from a processor without AVX512_BF16 on a host that has it, try `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI` for that deploy alone.
- `add_bias` is not reliable on the chip at 500 MHz and 0.95 V. Its first input came out wrong in 12 of 36 runs, and its second in all 15. At 475 MHz they were right in 13 of 13 and 16 of 16 runs, and at 450 MHz in 12 of 12 and 15 of 15. The errors that we could decode fit single bits of the chip's vector memory that are read wrong, though no read of the program starts before its data is there. Spacing out the products helped. With at most 83 products in 6,792 cycles, the second input was right at 500 MHz in 20 of 20 runs, but the compiler does not have this rule. The RTL gives the right output for the same program and the second input, so the error comes from the chip at this clock and voltage. Whether other chips have it is not known. At 500 MHz and 1.0 V it was right in all 10 runs before these speedups and in all 10 runs with them, so its row uses that setting.
- The other inputs of the table were right on the chip in every run. Those of `gelu_tanh_after_bias` and `smolvla_denoise` ran at least five times, and those of the new builds once at this link.
