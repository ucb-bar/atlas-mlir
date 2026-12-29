"""Run compiler-emitted programs on penguin-perfmodel (ATLAS_PENGUIN_ROOT), one launch per image."""
import json

import penguin_model


def execute(physical, memory, base, destination):
    """One launch on penguin-perfmodel: MEMORY preloaded at BASE, read back after the program halts at ECALL."""
    destination.mkdir(parents=True)
    binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in physical['instructions'])
    run, memory = penguin_model.run_at(binary, base, memory, interlocked=True, max_cycles=100_000_000,
                                       scratch=destination)
    assert run.halted and run.halt == 'ecall', (run.stop, run.halt, run.error)
    dram = [row for row in run.dma if row['mem'] == 'dram']
    stats = dict(cycles=run.cycles, total_instructions=run.instructions,
                 dram_read_bytes=sum(row['bytes'] for row in dram if row['op'] == 'load'),
                 dram_write_bytes=sum(row['bytes'] for row in dram if row['op'] == 'store'))
    (destination / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    return memory, stats
