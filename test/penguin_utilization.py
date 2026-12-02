"""Device-interval metrics following the team's pinned utilization contract."""

from collections import Counter

METHOD = 'https://github.com/ucb-bar/merlin/blob/b31fc8e22ebec7c9cca0a1a6785873fedf1716a1/examples/atlas/whole-model/UTILIZATION_METHOD.md'


def summarize(runs, useful_macs=None):
    totals, issued, busy, commands, instructions = (Counter() for _ in range(5))
    bins = [0] * 8
    launches = 0
    clocks, dram = set(), set()
    definition = None
    for run in runs:
        if (not run['completed'] or run['stop'] != 'Halt(Ecall)' or run['interlocks'] != 'none'
                or run['tile'] != 32 or run['numerics'] != 'rtl' or run['hardware'] != 'atlas'):
            raise ValueError('utilization requires completed strict Atlas RTL runs')
        activity = run['engine_activity']
        local = activity['cycles_by_mask']
        if (activity['bit_order'] != ['MXU0', 'MXU1', 'VPU'] or len(local) != 8
                or any(type(v) is not int or v < 0 for v in local)
                or sum(local) != run['cycles'] or activity['interval_cycles'] != run['cycles']):
            raise ValueError('activity bins do not cover the same device interval')
        if definition is not None and activity['definition'] != definition:
            raise ValueError('activity event definitions differ')
        definition = activity['definition']
        units = {u['name']: u['busy_cycles'] for u in run['units']}
        for bit, name in enumerate(('Matrix0', 'Matrix1', 'Vector0')):
            if sum(v for mask, v in enumerate(local) if mask & (1 << bit)) != units[name]:
                raise ValueError('activity bins differ from the model busy counters')
        launches += 1
        clocks.add(run['clock_ghz']); dram.add(run['dram_model'])
        bins = [a + b for a, b in zip(bins, local, strict=True)]
        for key in ('cycles', 'dram_read_bytes', 'dram_write_bytes'):
            totals[key] += run[key]
        issued.update(run['issued_macs']); busy.update(units)
        commands.update(run['dma_commands']); instructions.update(run['instruction_counts'])
    if not launches or totals['cycles'] <= 0 or len(clocks) != 1 or len(dram) != 1:
        raise ValueError('metrics require a nonempty, consistent model interval')
    cycles = totals['cycles']
    if useful_macs is not None:
        if (set(useful_macs) != {'mxu0', 'mxu1'} or any(type(v) is not int or v < 0 for v in useful_macs.values())
                or any(useful_macs[name] > issued[name] for name in useful_macs)):
            raise ValueError('useful work must be assigned to executed MXU work')
    units = {}
    for name in ('mxu0', 'mxu1'):
        work = None if useful_macs is None else useful_macs[name]
        units[name] = dict(useful_macs=work, issued_macs=issued[name], nominal_macs_per_cycle=1024,
                           useful_mac_utilization=None if work is None else work / (1024 * cycles),
                           issued_mac_utilization=issued[name] / (1024 * cycles),
                           source_work_efficiency=None if work is None or not issued[name] else work / issued[name],
                           useful_macs_per_cycle=None if work is None else work / cycles)
    read, write = totals['dram_read_bytes'], totals['dram_write_bytes']
    active = busy['DMA0']
    overlap = lambda bits: sum(v for mask, v in enumerate(bins) if mask & bits == bits) / cycles
    return dict(schema='atlas.penguin-utilization.v1', method=METHOD,
                interval=dict(scope='sum of device reset-to-drain intervals', cycles=cycles, launches=launches,
                              host_execution_and_launch_overhead_included=False, physical_dbg1_measured=False),
                model_clock_ghz=next(iter(clocks)), dram_model=next(iter(dram)),
                mac_convention='one multiply-accumulate is one MAC; source zeros count, compiler padding does not',
                mxu=units, dual_mxu_nominal_macs_per_cycle=2048,
                dual_mxu_useful_mac_utilization=None if useful_macs is None else sum(useful_macs.values()) / (2048 * cycles),
                engine_activity=dict(definition=definition, bit_order=['MXU0','MXU1','VPU'], cycles_by_mask=bins,
                                     busy_cycles=dict(busy), duty={name:v/cycles for name,v in busy.items()},
                                     overlap_mxu0_mxu1=overlap(3), overlap_mxu0_vpu=overlap(5),
                                     overlap_mxu1_vpu=overlap(6), overlap_all_three=overlap(7),
                                     any_mxu_or_vpu_busy=1-bins[0]/cycles),
                dma=dict(requested_read_bytes=read, requested_write_bytes=write, commands=dict(commands),
                         active_cycles=active, requested_bytes_per_cycle=(read+write)/cycles,
                         requested_bytes_per_active_cycle=(read+write)/active if active else None,
                         useful_macs_per_requested_byte=None if useful_macs is None or not read+write
                         else sum(useful_macs.values())/(read+write), useful_logical_bytes=None),
                issued_instruction_counts=dict(instructions),
                vpu_useful_throughput=None, vpu_useful_utilization=None, hardware_roofline=None,
                unqualified=['VPU source operation decomposition and initiation rates',
                             'logical minimum tensor traffic', 'TL100 SerialTL bandwidth', 'end-to-end target cycles'])
