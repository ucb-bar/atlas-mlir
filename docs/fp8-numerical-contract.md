# FP8 numerical contract

The [authored deployment flow](deployment.md) preserves source weight
bytes and binds numerical behavior to the selected operations and placement.

## Export representation and granularity

`atlas.qlinear`, `atlas.qk_matmul` and `atlas.pv_matmul` consume ordered
`(lhs_codes,lhs_exp,rhs_codes,rhs_exp[,bias])`. The codes are i8 storage of
logical uint8 E4M3FN bytes; exponents are signed i32 values. Logical NT operands
are `[...,M,K]` and `[...,N,K]`, producing `[...,M,N]`. Batch axes broadcast;
scale tensors must broadcast to their respective operand and must not vary
along K. A product's units are restored with `2**(lhs_exp+rhs_exp)`, **not** the
negative sum. A source f32 diagnostic path instead encodes with pre-encode
scales and restores their negative sum; do not conflate the two conventions.

The selected value admission route is unbiased and checks each batch slice as
one rank-two contraction: both operands carry the same batch prefix, or the
right operand is one shared rank-two weight; other broadcasts refuse. It accepts
scalar, per-row, or per-batch exponents, normalizing explicit axes before the
generic value check. It does not claim dynamic quantizer or biased compilation
coverage. Unchanged authored weights and codes remain inputs, not newly encoded
parameters. Export source metadata still requires uint8 code meaning, int32
exponents, NT orientation, zero unfolded pop shift, output dtype and bias order.
The [intake guide](already-quantized-intake.md) describes source binding and
byte preservation.

Exported codes are decoded in Merlin's `e4m3fn-zero-flush` decoding, which is
atlas-torchao's: exponent field 0 and the codes 0x7f and 0xff are zero with the
code's sign. The name covers code decoding only;
the unpacker's flush and saturation after scaling are covered by the exponent bounds
and the BF16-normal readout rule below. That meaning does not imply MXU admission:
Atlas's selected cap448 route admits only `{0} ∪ [8,126] ∪ [136,254]`;
negative zero, nonzero codes with exponent field 0, 0x7f and 0xff refuse. Operand exponents are
bounded to [-127,127], pair sums to [-133,127]. The sum bound guarantees only a
finite nonzero BF16 scale, not a valid final value. After execution, nonzero
readout and restored result must be finite normal BF16; zero remains allowed.
Result-dependent checks, device status checking and publication of outputs only
on success remain runtime obligations, not discharged by this input helper.

## Activation encoding

Atlas static/dynamic activation packing is distinct from preserving prequantized
weights. f32 activations first round to BF16 using RNE. The packer rounds the
normal significand ties-to-even (including carry), then flushes values below
minimum normal to **positive zero**, and saturates at signed ±448. BF16 zero,
subnormals and NaNs map to positive zero; infinities saturate. This is not an
unrestricted IEEE E4M3 cast and does not preserve zero signs or NaN payloads.

Static quantization returns its authored i32 exponent. Packing clamps only the
shift to [-127,127]; it does not clamp that returned exponent. Consequently a
quantizer with an out-of-range authored exponent is not admitted automatically
by the contraction's stricter exponent domain. Dynamic `ref` uses
`floor(log2(amax))-8` for nonzero finite amax, else zero. `nc` increments that
exponent if the normalized significand exceeds 1.75; subnormal BF16 amax uses
its separately implemented exponent calculation. amax ignores NaN/Inf but
includes finite subnormals. Tensor reduction shares one exponent; token reduces
the last dimension; head reduces the last two; block reduces consecutive rows;
head_block bounds rows within each head. Block exponents repeat per constituent
row. These rules belong to Atlas activation-quantizer families, not to generic
FP8 decoding. The authored device path is in `authored_quantize.py` and `dynamic_body.py`.
It admits static tensor and dynamic head quantization with rule `ref` and raw uint8 codes.

## Selected accumulation and ordered epilogue

The selected implementation is MXU1/model47 cap448 anchor arithmetic, not MXU0
and not an exact floating dot. Preserve the implementation's integer anchor,
truncating alignment, 32-bit wrapping accumulation, short-sum normalization,
ascending K32 steps, reset followed by BF16-seeded continuation, positive-zero
inactive lanes, and BF16 RNE readout after **each instruction**. K64 therefore
retains the K32 rounding boundary. Input decoding or nonzero admission tests
alone do not verify that accumulator. See [the lane implementation](../python/atlas_mlir_native/mxu1_lane.py)
and [the K32 domain test](../test/test_quantized_k32_domain.py).

The following equations specify one output lane of the selected model47 route
(`mxu1_lane.py:mxu1_cap448_lane`, attributed there to unmodified npu_model
`b97b2f5a97e432141c4ef8504bec396651d77a8f:configs/rtl_math.py:ipt_row`).
They describe the selected contract. Round 4's separate scalar comparisons and
device-region model executions are scoped below; no RTL simulation was run.
For each nonzero FP8 pair with exponent fields `ea, eb`, fractions `fa, fb`:

- `p=(8+fa)*(8+fb)`, `c=p>>7`, `E=ea+eb-14+c`,
  `S=128|((p if c else p<<1)&127)`, with sign XOR of the input signs.
- Include the previous BF16 partial's unbiased exponent in the anchor maximum
  if it is nonzero. `A=max(product E, seed exponent)+7`.
  Each product contributes signed `((S<<24)>>(A-E))`: alignment truncates
  magnitude before applying sign. Products with either operand +0 contribute 0.
- For BF16 seed exponent field `pe` and fraction `pm`, let
  `q=A-(pe-127)-24`, `T=(128 if pe else 0)|pm`.
  Its aligned magnitude is 0 if `q>=32` or `q<-31`, `T>>q` if `q>=0`,
  otherwise `(T<<(-q))&0xffffffff`. Apply its sign and add to the products.
  Wrap the sum to signed i32. A zero sum produces +0.
- For nonzero signed sum `z`, `L=floor(log2(abs(z)))`, `d=max(0,L-7)`.
  Keep the top eight bits and the discarded remainder; normalize sums shorter
  than eight bits by left shift `max(0,7-L)`. Increment the kept significand
  when remainder exceeds halfway, or equals halfway and the kept LSB is odd.
  A carry to 256 shifts once and increments `L`. Output BF16 exponent field
  is `L+A-31+127`. Exponents <=0 flush to +0; >=255 saturate to signed
  maximum finite BF16 (0x7f7f/0xff7f); otherwise emit sign, exponent and fraction.

Each ascending K32 instruction uses this result as the next seed; reset uses
+0. Padding contributes +0. This is distinct from summing all decoded products
exactly and rounding once. For example, 1 plus a 1/256 contribution in each of
two instructions rounds at each boundary to 1 (0x3f80), whereas rounding their
combined exact value once gives 1+1/128 (0x3f81). This is a contract witness,
not a result obtained from a device. A source ordinary float matmul must not
be relabeled with this selected arithmetic without explicit authorization.

On the source bias separation and host RNE route, the ordered sequence is
contraction/readout, exponent restoration, output cast,
source bias addition if present, then source activation if present. f32 output
is exact widening of restored BF16, not f32 accumulation. The source BF16 bias
is `RNE_BF16(cast_output(restored_readout)+bias)`. Primitive Atlas VPU addition
rounds in FP32 then chops to BF16. For nonzero operands `1 + 3/512`, RNE yields
BF16 `0x3f81`, chopping yields `0x3f80`. For f32 output the source bias add
uses f32 RNE after the output cast; a BF16 chop is not that contract either.
MXU truncated alignment/wrap and its
per-instruction RNE are a third, distinct numerical contract. Bias as an MXU
seed, pre-scale bias, primitive VPU replacement, or reordered activation cannot
be silently fused. An exact corrected device RNE implementation can be a
separate admitted family with its domain/status checks; a mode name containing
“rne” does not qualify the primitive. Invalid infinity operations and NaNs must
retain source-specific refusal/handling, not inherit quantizer behavior.

## Authored deployment readout

Authored QLinear and QConv2D apply BF16 VMUL once after the final ascending
K32 readout. They apply VADD only when an intrinsic bias is present. VMUL
rounds to nearest even at BF16 precision. VADD adds in FP32 and truncates to
BF16, following atlas-torchao `contraction_nt`. Authored QK and PV widen the
scaled BF16 words to F32. PV requires zero `pop_shift`.

The signed exponent sum must be in `[-133, 127]`, including for a zero
accumulator. The compiler checks known sums, and generated host C checks
actual sums. The domain admits finite BF16 outputs including subnormals and
signed zeros, with finite bias when present. At either signed maximum finite
BF16 result, a same-sign bias of magnitude at least `2^119` is refused.
