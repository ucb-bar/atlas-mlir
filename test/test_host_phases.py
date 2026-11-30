"""The optional per-phase host cycle record in the step harness and its UART record."""
import re
import shutil
import subprocess

import pytest

from atlas_mlir.chiprunner.kit_manifest import MEASUREMENT_RECORDS, console_errors, without_measurements
from atlas_mlir.chiprunner.run_kit import step_hashes
from atlas_mlir.deployment_link import _HOST_PHASES, harness_source

DEVICE = 'ATLAS DEVICE STARTS 2 CYCLES 96 RETIRED 40 HOST 120 MAX 64'
PHASES = 'ATLAS PHASES CLEAR 7 LOAD 1 LOADS 1 WORDS 4 REUSES 0 START 2 WAIT 3 IN 5 INBYTES 64 OUT 6 OUTBYTES 32'
DIGEST = 'b' * 64
ROWS = [dict(id='out', role='output')]
STEP = ['ATLAS STATUS 0 CYCLES 500', f'ATLAS HASH out output {DIGEST}', 'ATLAS COMPLETE']

# A fake runtime: each clock read advances 10 cycles, so one timed copy is 10 cycles whatever it moves.
DRIVER = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define RECORD_TAG "ATLAS"
typedef struct { uint64_t load_ticks,start_ticks,wait_ticks; } atlas_host_timings;
static struct { uint64_t image_loads,image_reuses,imem_words_written; atlas_host_timings timings; } host={2,5,700,{11,13,17}};
static uint64_t now=1000;
static uint64_t cycles(void *u) { (void)u; return now+=10; }
static uint8_t device[64];
int atlas_host_direct_memory_write(void *c,uintptr_t a,const uint8_t *s,size_t n) { (void)c; memcpy(device+a,s,n); return 0; }
int atlas_host_direct_memory_read(void *c,uintptr_t a,uint8_t *d,size_t n) { (void)c; memcpy(d,device+a,n); return 0; }
static void emit(const char *s) { fputs(s,stdout); }
static void number(uint64_t n) { printf("%llu",(unsigned long long)n); }
PHASES
int main(void) {
  uint8_t data[48]={1,2,3}, back[48];
  timed_memory_write(0,0,data,48); timed_memory_write(0,48,data,16); timed_memory_read(0,0,back,48);
  phase.clear=9;
  emit_host_phases();
  return back[2]!=3;
}
'''


def test_phase_harness_times_the_clear_and_tile_copies_and_reports_after_the_device_record():
    text = harness_source([], counters=True, phases=True)
    assert 'atlas_tile_memory_io io={timed_memory_write,timed_memory_read,0};' in text
    assert 'phase.clear=cycles(0)-clear;' in text
    assert 'if(result) return 1; emit_device_counters(); emit_host_phases(); fence();' in text
    alone = harness_source([], phases=True)
    assert 'if(result) return 1; emit_host_phases(); fence();' in alone and 'counted_read32' not in alone


def test_record_sums_copy_cycles_and_bytes_and_reads_the_runtime_totals(tmp_path):
    compiler = shutil.which('gcc')
    assert compiler, 'gcc is required'
    source = tmp_path / 'driver.c'
    source.write_text(DRIVER.replace('PHASES', _HOST_PHASES))
    subprocess.run([compiler, '-std=c11', '-Wall', '-Werror', str(source), '-o', str(tmp_path / 'driver')], check=True)
    result = subprocess.run([str(tmp_path / 'driver')], capture_output=True, text=True, check=True)
    # BIND (the deployment bind's host cycles) follows CLEAR; this driver binds nothing.
    assert result.stdout == ('ATLAS PHASES CLEAR 9 BIND 0 LOAD 11 LOADS 2 WORDS 700 REUSES 5 START 13 WAIT 17 '
                             'IN 20 INBYTES 64 OUT 10 OUTBYTES 48\n')
    assert re.fullmatch('ATLAS' + MEASUREMENT_RECORDS[1], result.stdout.strip())


def test_uart_checks_admit_the_records_only_directly_after_status_and_in_order():
    for records in ([PHASES], [DEVICE, PHASES]):
        lines = [STEP[0], *records, *STEP[1:]]
        assert without_measurements(lines, 'ATLAS') == STEP
        assert step_hashes(ROWS, '\n'.join(lines) + '\n', 'ATLAS') == {'out': DIGEST}
        manifest = dict(expected_hashes=[dict(name='out', role='output', sha256=DIGEST)])
        assert console_errors(manifest, ('\n'.join(lines) + '\n').encode(), 'ATLAS') == []
    for lines in ([STEP[0], PHASES, DEVICE, *STEP[1:]], [STEP[0], PHASES, PHASES, *STEP[1:]],
                  [*STEP[:2], PHASES, STEP[2]], [STEP[0], PHASES + ' X', *STEP[1:]]):
        with pytest.raises(Exception, match='malformed'):
            step_hashes(ROWS, '\n'.join(lines) + '\n', 'ATLAS')
