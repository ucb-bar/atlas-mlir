"""The optional per-start Atlas CSR measurement in the step harness and its UART record."""
import shutil
import subprocess

import pytest

from atlas_mlir.chiprunner.kit_manifest import console_errors, without_measurements
from atlas_mlir.chiprunner.run_kit import step_hashes
from atlas_mlir.deployment_link import _DEVICE_COUNTERS, _HARNESS, harness_source

RECORD = 'ATLAS DEVICE STARTS 2 CYCLES 96 RETIRED 40 HOST 120 MAX 64'
DIGEST = 'a' * 64
ROWS = [dict(id='out', role='output')]
STEP = ['ATLAS STATUS 0 CYCLES 500', f'ATLAS HASH out output {DIGEST}', 'ATLAS COMPLETE']

# A fake CSR file: one start whose counter wraps, after a stale halt from the previous start stays visible for one poll.
DRIVER = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define RECORD_TAG "ATLAS"
#define MERLIN_DEPLOYMENT_CSR_BASE 0x40000
#define ATLAS_CSR_CYCLES 0x00
#define ATLAS_CSR_RETIRED 0x04
#define ATLAS_CSR_STATUS 0x08
#define ATLAS_CSR_EXEC_CONTROL 0x18
static uint32_t now=0xffffffe0u, retired=7, status=5; static uint64_t host=1000; static int started, polls;
uint32_t atlas_host_direct_read32(void *c,uintptr_t a) {
  (void)c; now+=8;
  if(a==0x40000) return now;
  if(a==0x40004) return retired;
  if(!started) return status;
  polls++;
  if(polls==1) return 5;
  if(polls==2) { retired=12; return 0; }
  return 5;
}
void atlas_host_direct_write32(void *c,uintptr_t a,uint32_t w) { (void)c; if(a==0x40018&&w==1) started=1; }
static uint64_t cycles(void *u) { (void)u; return host+=10; }
static void emit(const char *s) { fputs(s,stdout); }
static void number(uint64_t n) { printf("%llu",(unsigned long long)n); }
COUNTERS
int main(void) {
  counted_write32(0,0x40018,1);
  for(int i=0;i<4;i++) counted_read32(0,0x40008);
  emit_device_counters();
  return device.open;
}
'''


def test_default_harness_is_unchanged():
    assert harness_source([(0x200c0000, 64)]) == _HARNESS.replace('ATLAS_WINDOW_ZERO', '{0x200c0000,64},')


def test_measurement_harness_routes_mmio_and_reports_after_a_good_status():
    text = harness_source([], counters=True)
    assert 'atlas_host_mmio mmio={counted_read32,counted_write32,0};' in text
    assert 'if(result) return 1; emit_device_counters(); fence();' in text


def test_a_stale_halt_is_not_counted_and_a_wrapped_counter_is_a_modular_difference(tmp_path):
    compiler = shutil.which('gcc')
    assert compiler, 'gcc is required'
    source = tmp_path / 'driver.c'
    source.write_text(DRIVER.replace('COUNTERS', _DEVICE_COUNTERS))
    subprocess.run([compiler, '-std=c11', '-Wall', '-Werror', str(source), '-o', str(tmp_path / 'driver')], check=True)
    result = subprocess.run([str(tmp_path / 'driver')], capture_output=True, text=True, check=True)
    # Each read advances the fake clock by 8. The start samples CYCLES at 0xfffffff0; three polls of two reads and the
    # closing CYCLES read are 7 reads later, at 0x28 after the wrap, so the span is 56.
    fields = result.stdout.split()
    assert fields[:3] == ['ATLAS', 'DEVICE', 'STARTS'] and fields[3] == '1'
    assert fields[5] == fields[-1] == '56' and fields[7] == '5'


def test_uart_checks_admit_the_record_only_directly_after_status():
    assert step_hashes(ROWS, '\n'.join([STEP[0], RECORD, *STEP[1:]]) + '\n', 'ATLAS') == {'out': DIGEST}
    assert without_measurements([STEP[0], RECORD, *STEP[1:]], 'ATLAS') == STEP
    for lines in ([*STEP[:2], RECORD, STEP[2]], [STEP[0], RECORD, RECORD, *STEP[1:]], [STEP[0], RECORD + ' X', *STEP[1:]]):
        with pytest.raises(Exception, match='malformed'):
            step_hashes(ROWS, '\n'.join(lines) + '\n', 'ATLAS')


def test_kit_console_check_admits_the_record():
    manifest = dict(expected_hashes=[dict(name='out', role='output', sha256=DIGEST)])
    assert console_errors(manifest, ('\n'.join([STEP[0], RECORD, *STEP[1:]]) + '\n').encode(), 'ATLAS') == []
    assert console_errors(manifest, ('\n'.join([*STEP[:2], RECORD, STEP[2]]) + '\n').encode(), 'ATLAS')
