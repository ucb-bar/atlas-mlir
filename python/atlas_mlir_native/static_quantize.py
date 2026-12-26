"""Exact fixed-exponent activation packing with authored exponent output."""
import numpy as np


def pack_bf16(values, exponent):
    """Bit implementation of Atlas BF16 RNE-significand then flush/saturate."""
    b=np.asarray(values,dtype=np.uint16).astype(np.uint32)
    sign=b>>15; e=(b>>7)&255; mant=b&127
    trunc=(128|mant)>>4; tail=(128|mant)&15
    rounded=trunc+((tail>8)|((tail==8)&((trunc&1)!=0)))
    carry=rounded==16
    final=e.astype(np.int64)-127-max(-127,min(127,int(exponent)))+carry
    fraction=np.where(carry,0,(rounded-8)&7)
    sat=np.where(sign,254,126)
    code=(sign<<7)|(((final+7)&15)<<3)|fraction
    code=np.where((code&127)==127,sat,code)
    code=np.where(final>8,sat,np.where(final< -6,0,code))
    code=np.where((e==255)&(mant==0),sat,code)
    return np.where((e==0)|((e==255)&(mant!=0)),0,code).astype(np.uint8)


def emit_pack(name, *, count, fixed, dtype, code_index=0, exponent_index=1, groups=1):
    """Pack dense activations with a fixed exponent or a live reference exponent per group."""
    if count <= 0 or groups <= 0 or count % groups or (fixed is not None and groups != 1):
        raise ValueError("invalid activation exponent grouping")
    source_bytes = count * (2 if dtype == 'bf16' else 4)
    read=("uint16_t value; __builtin_memcpy(&value,x+2u*i,2u); uint32_t b=value;" if dtype=='bf16' else
        "uint32_t value; __builtin_memcpy(&value,x+4u*i,4u); uint32_t b=((value&0x7f800000u)==0x7f800000u)?((value&0x007fffffu)?0x7fc0u:(value>>16)):((value+0x7fffu+((value>>16)&1u))>>16);")
    group_size = count // groups
    if fixed is None:
        observe = f"""
    uint32_t max_bits = 0;
    for (size_t i = begin; i < begin + {group_size}u; ++i) {{
      {read}
      const uint32_t abs_bits = b & 0x7fffu;
      if (abs_bits < 0x7f80u && abs_bits > max_bits) max_bits = abs_bits;
    }}
    int32_t scale = 0;
    if (max_bits >= 128u) {{
      scale = (int32_t)(max_bits >> 7) - 135;
    }} else if (max_bits) {{
      scale = -141;
      for (uint32_t bits = max_bits; bits > 1u; bits >>= 1) ++scale;
    }}
"""
    else:
        observe = f"int32_t scale = {fixed};"
    exponent_bytes = 4 * groups
    return f"""
#include <stddef.h>
#include <stdint.h>
static int {name}_range(const void *p,size_t n) {{ return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }}
static int {name}_overlap(const void *a,size_t an,const void *b,size_t bn) {{ return (uintptr_t)a<(uintptr_t)b+bn && (uintptr_t)b<(uintptr_t)a+an; }}
int {name}(void *context,const void *const *inputs,void *const *outputs) {{
  (void)context;
  if (!inputs || !outputs) return 1;
  const uint8_t *x=inputs[0]; uint8_t *codes=outputs[{code_index}]; void *exponent=outputs[{exponent_index}];
  if (!{name}_range(x,{source_bytes}u) || !{name}_range(codes,{count}u) || !{name}_range(exponent,{exponent_bytes}u) ||
      {name}_overlap(x,{source_bytes}u,codes,{count}u) || {name}_overlap(x,{source_bytes}u,exponent,{exponent_bytes}u) ||
      {name}_overlap(codes,{count}u,exponent,{exponent_bytes}u)) return 1;
  for (size_t group = 0; group < {groups}u; ++group) {{
    const size_t begin = group * {group_size}u;
    {observe}
    __builtin_memcpy((uint8_t *)exponent + 4u * group, &scale, 4u);
    const int32_t shift = scale < -127 ? -127 : scale > 127 ? 127 : scale;
    for (size_t i = begin; i < begin + {group_size}u; ++i) {{
      {read}
      uint32_t sign=b>>15,e=(b>>7)&255u,mant=b&127u,sat=sign?254u:126u;
      uint32_t trunc=(128u|mant)>>4,tail=(128u|mant)&15u;
      uint32_t rounded=trunc+(tail>8u || (tail==8u && (trunc&1u))),carry=rounded==16u;
      int64_t final=(int64_t)e-127-shift+(int64_t)carry;
      uint32_t code=(sign<<7)|(((uint32_t)(final+7)&15u)<<3)|(carry?0u:((rounded-8u)&7u));
      if ((code&127u)==127u) code=sat;
      if (final>8) code=sat; else if (final< -6) code=0u;
      if (e==255u && !mant) code=sat;
      if (!e || (e==255u && mant)) code=0u;
      codes[i]=(uint8_t)code;
    }}
  }}
  return 0;
}}
"""
