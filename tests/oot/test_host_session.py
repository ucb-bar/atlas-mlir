"""Host phase admission and execution through the Atlas OOT runtime."""

import subprocess
from pathlib import Path

import pytest

from merlin.infra.toolchains import ToolNotFound
from merlin.oot.engines.base import ToolsMissing
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import HostProfile, compile_host
from merlin.runtime.toolchain import Tools

REPO = Path(__file__).resolve().parents[2]


def test_spike_host_phase_runs_bf16_rounding_with_reused_heap(tmp_path):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
        tools = Tools.find()
    except (ToolNotFound, ToolsMissing) as error:
        pytest.skip(str(error))
    spike = tools.bin / "spike"
    if not spike.is_file():
        pytest.skip("Spike is required for RV64 object execution")
    profile = HostProfile.load(REPO)
    tools = Tools.find(profile.toolchain)
    source = tmp_path / "source.mlir"
    source.write_text("""
module {
  func.func private @touch(memref<131072xf32>)
  func.func @forward(%in: tensor<1xf32>) -> tensor<1xbf16> {
    %tmp = memref.alloc() : memref<131072xf32>
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    memref.store %x, %tmp[%zero] : memref<131072xf32>
    func.call @touch(%tmp) : (memref<131072xf32>) -> ()
    %a = memref.load %tmp[%zero] : memref<131072xf32>
    %b = arith.truncf %a : f32 to bf16
    %empty = tensor.empty() : tensor<1xbf16>
    %out = tensor.insert %b into %empty[%zero] : tensor<1xbf16>
    return %out : tensor<1xbf16>
  }
}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 2, 30, profile=profile)
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
extern void forward(const uint32_t *, uint16_t *);

void touch(volatile float *ptr) {
  ptr[0] = ptr[0];
}

int main(void) {
  const uint32_t inputs[] = {0x3f808000, 0x3f818000, 0x80000000, 0x7f800000};
  const uint16_t wanted[] = {0x3f80, 0x3f82, 0x8000, 0x7f80};
  for (int i = 0; i < 64; ++i) {
    uint16_t out = 0xffff;
    forward(&inputs[i % 4], &out);
    if (out != wanted[i % 4])
      return 1;
  }
  return 0;
}
""")
    elf = tmp_path / "program.elf"
    assert tools.link([runner, artifact], elf, host=True, link_inputs=profile.link_inputs) == ""
    subprocess.run([spike, elf], check=True, capture_output=True, timeout=30)
