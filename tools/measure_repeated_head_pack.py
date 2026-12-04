"""Measure retired RV64 instructions for the published host packer on a repeated KV tensor.

Run with --spike PATH --cc riscv64-unknown-elf-gcc --out FRESH_DIRECTORY.
The timed intervals cover only the callbacks. Building and checking the
dense and compact inputs/outputs, including the broadcast, is outside them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from atlas_mlir_native.static_quantize import emit_pack


STARTUP = """
.section .text.start,"ax"
.globl _start
_start:
    la sp, stack_top
    call measure
    la t0, tohost
    slli a0, a0, 1
    ori a0, a0, 1
    sd a0, 0(t0)
1:  j 1b
.section .bss
.balign 16
.skip 4096
stack_top:
.section .tohost,"aw"
.balign 64
.globl tohost, fromhost
tohost: .dword 0
fromhost: .dword 0
.section .data
.balign 8
.globl begin_signature, end_signature
begin_signature: .dword 0, 0, 0
end_signature:
"""

HARNESS = """
#include <stdint.h>
#include <string.h>
enum { groups = 32, repeat = 8, elements = 64 * 64, size = groups * elements };
static uint16_t compact[size / repeat], dense[size];
static uint8_t baseline[size], candidate[size], private_codes[size / repeat];
static int32_t old_exp[groups], new_exp[groups], private_exp[groups / repeat];
extern uint64_t begin_signature[3];
int private_pack(void *, const void *const *, void *const *);
int baseline_pack(void *, const void *const *, void *const *);
int candidate_pack(void *, const void *const *, void *const *);

static inline uint64_t instructions(void) {
    uint64_t count;
    __asm__ volatile ("rdinstret %0" : "=r"(count) :: "memory");
    return count;
}
int measure(void) {
    for (unsigned i = 0; i < size / repeat; ++i)
        compact[i] = (uint16_t)(i * 1031u + 137u);
    for (unsigned head = 0; head < groups; ++head)
        memcpy(dense + head * elements, compact + head / repeat * elements, elements * 2u);
    const void *original[] = {dense}, *folded[] = {compact};
    void *old[] = {baseline, old_exp}, *new[] = {candidate, new_exp};
    uint64_t begin = instructions();
    int status = baseline_pack(0, original, old);
    begin_signature[0] = instructions() - begin;
    begin = instructions();
    status |= candidate_pack(0, folded, new);
    begin_signature[1] = instructions() - begin;
    void *unique[] = {private_codes, private_exp};
    begin = instructions();
    status |= private_pack(0, folded, unique);
    begin_signature[2] = instructions() - begin;
    for (unsigned head = 0; head < groups; ++head) {
        if (old_exp[head] != private_exp[head / repeat] ||
            memcmp(baseline + head * elements, private_codes + head / repeat * elements, elements))
            return 1;
    }
    return status || memcmp(baseline, candidate, sizeof baseline) || memcmp(old_exp, new_exp, sizeof old_exp);
}
"""
LINK = """ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { *(.text.start) *(.text*) }
    . = ALIGN(4096);
    .data : { *(.rodata*) *(.srodata*) *(.data*) *(.sdata*) }
    .tohost : { *(.tohost) }
    .bss : { *(.bss*) *(.sbss*) *(COMMON) }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spike", required=True)
    parser.add_argument("--cc", default="riscv64-unknown-elf-gcc")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name, content in (("start.S", STARTUP), ("measure.c", HARNESS), ("measure.ld", LINK)):
        (out / name).write_text(content)
    shape = dict(count=32 * 64 * 64, groups=32, dtype="bf16", fixed=None)
    for name, repeat in (("baseline", 1), ("candidate", 8)):
        (out / f"{name}.c").write_text(emit_pack(f"{name}_pack", group_repeat=repeat, **shape))
    (out / "private.c").write_text(emit_pack("private_pack", **dict(shape, groups=4, count=4 * 64 * 64)))
    flags = ["-O2", "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-msmall-data-limit=0",
             "-mno-relax", "-nostartfiles", "-T", "measure.ld"]
    subprocess.run([args.cc, *flags, "start.S", "measure.c", "baseline.c", "candidate.c", "private.c", "-o", "measure.elf"],
                   cwd=out, check=True)
    subprocess.run([args.spike, "-m16", "+signature=counts.txt", "+signature-granularity=8", "measure.elf"],
                   cwd=out, check=True, timeout=60)
    old, dense, compact = [int(value, 16) for value in (out / "counts.txt").read_text().split()]
    result = dict(scope="Spike RV64 retired instructions, host quantizer callback only", shape=[1, 32, 64, 64],
                  identical_heads=8, equal_code_bytes=131072, equal_exponents=32,
                  baseline_instructions=old, folded_dense_instructions=dense, private_rhs_instructions=compact,
                  compiler_flags=flags,
                  compiler=subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
                  elf_sha256=hashlib.sha256((out / "measure.elf").read_bytes()).hexdigest())
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
