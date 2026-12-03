"""Replay a published native application at its real addresses with Penguin.

This development checker does not replace the qualified functional/ELF gates.
It executes the original generated driver and linked native host regions, keeps
device memory separate from host memory, and never supplies reference outputs
to the device model. Successful launches retain compact hashes and counters;
the first launch of each image and every failure retain complete raw evidence.
"""

from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import numpy as np

from atlas_mlir.deploy import check_hashes, digest
from atlas_mlir.exactness.check_model import FixedWindow, build_library
from atlas_mlir.exactness.resident_schedule import resident_schedule
from atlas_mlir.exactness.model_runtime import (
    MEMORY, READ, WRITE, ModelRuntime, active_dram_prefix,
    check_immutable_memory, output_ranges,
)
from penguin_model import PersistentRunner, build_record, execute
from penguin_utilization import summarize


class PenguinRuntime(ModelRuntime):
    def __init__(self, deployment, images, plans, out, launcher):
        self.launcher = launcher
        self.before = build_record(Path(os.environ['ATLAS_RUST_NPU_MODEL']))
        if profile := deployment.get('development_memory'):
            if (profile['backend'] != 'penguin-perfmodel'
                    or profile['model_commit'] != self.before['simulator_commit']
                    or profile['model_binary_sha256'] != self.before['binary_sha256']):
                raise ValueError('development placement selects a different Penguin build')
        self.base = deployment['window']['address']
        limit = deployment['window_required_bytes']
        extent = max(active_dram_prefix(plan, self.base, limit) for plan in plans.values())
        self.tile_extent = extent
        self.memory = bytearray([0xa5]) * ((extent + 8191) // 4096 * 4096)
        self.images, self.plans, self.output = images, plans, out
        calls = [c for c in deployment['calls'] if c['placement'] == 'accelerator']
        self.useful = None if any('source_contraction' not in c for c in calls) else {
            unit: sum(c['source_contraction']['useful_macs'][unit] for c in calls) for unit in ('mxu0', 'mxu1')}
        out.mkdir(parents=True)
        self.imem, self.errors, self.seen = {}, [], set()
        self.starts, self.polls, self.running = 0, 0, False
        self.imem_writes = 0
        self.residency = resident_schedule(deployment)
        self.residency_record = deployment['provider'].get('imem_residency')
        self.totals, self.transfers = Counter(), Counter()
        self.callbacks = READ(self.read), WRITE(self.write), MEMORY(self.put), MEMORY(self.get)
        # The shared reset-entry host callback implementation has this CSR map.
        if deployment['host_map'] != dict(imem_address=0x20000, imem_bytes=131072, csr_address=0x40000):
            raise ValueError('unsupported reset-entry host map')

    def write(self, _, address, word):
        if 0x20000 <= address < 0x40000 and address % 4 == 0:
            if self.running or self.errors:
                self.errors.append('instruction write before successful device completion')
                return
            if address == 0x20000 and self.residency is None:
                self.imem.clear()
            self.imem[(address - 0x20000) // 4] = word
            self.imem_writes += 1
            return
        if address != 0x40018 or word != 1 or self.running or self.errors:
            self.errors.append(f'unexpected launch CSR {address:#x}:{word}')
            return
        self.starts += 1
        self.polls, self.running = 0, True
        folder = self.output / f'launch-{self.starts:06d}'
        try:
            if self.residency is None:
                words = [self.imem[i] for i in range(len(self.imem))]
                raw = b''.join(word.to_bytes(4, 'little') for word in words)
                identity = sha256(raw).hexdigest()
                if self.images.get(identity) != raw:
                    raise ValueError('launched image differs from publication')
                frame = None
            else:
                identity, words, frame = self._resident_start()
            initial = bytes(self.memory)
            physical = {'instructions': [{'word_u32': word} for word in words]}
            actual, stats = execute(physical, initial, self.base, folder, launcher=self.launcher, image_frame=frame)
            check_immutable_memory(initial, actual, output_ranges(self.plans[identity], self.base, len(initial)))
            self.memory[:] = actual
            record = dict(index=self.starts, image_sha256=identity,
                          imem_entry=None if frame is None else frame[0],
                          input_sha256=sha256(initial).hexdigest(), output_sha256=sha256(actual).hexdigest(),
                          stats=stats, protected_memory_unchanged=True)
            with (self.output / 'launches.jsonl').open('a') as log:
                log.write(json.dumps(record, separators=(',', ':')) + '\n')
            for key in ('cycles', 'dram_read_bytes', 'dram_write_bytes', 'total_instructions'):
                self.totals[key] += stats[key]
            if identity in self.seen:
                shutil.rmtree(folder)
            self.seen.add(identity)
            if self.starts % 100 == 0:
                print(f'{self.output.parent.name}: {self.starts} launches, {self.totals["cycles"]} device cycles', flush=True)
        except Exception as error:
            self.errors.append(repr(error))

    def _resident_start(self):
        if self.starts > len(self.residency['starts']):
            raise ValueError('start beyond the published resident schedule')
        identity, entry = self.residency['starts'][self.starts - 1]
        body = self.images[identity]
        end = entry + len(body) // 4
        if type(entry) is not int or not 2 <= entry < end <= self.residency['imem_words']:
            raise ValueError('resident image frame exceeds instruction memory')
        imm = 2 * entry
        jump = ((imm >> 20) << 31) | (((imm >> 1) & 0x3ff) << 21) | (((imm >> 11) & 1) << 20) | (imm & 0xff000) | 0x6f
        if self.imem.get(0) != jump or self.imem.get(1) != 0x13:
            raise ValueError('resident entry differs from the scheduled image')
        if any(self.imem.get(entry + i // 4) != int.from_bytes(body[i:i+4], 'little') for i in range(0, len(body), 4)):
            raise ValueError('resident image differs from the published body')
        # Preserve the full installed image, including other cached bodies.
        # The Rust execution guard refuses entry into any of those other words.
        return identity, [self.imem.get(i, 0x13) for i in range(max(self.imem) + 1)], (entry, end)

    def _transfer(self, operation, address, value, count):
        if self.running or self.errors:
            raise ValueError('host transfer precedes successful device completion')
        offset = address - self.base
        if not 0 <= offset <= offset + count <= len(self.memory):
            raise ValueError('host transfer exceeds the published tile window')
        if operation == 'write':
            payload = ct.string_at(value, count)
            self.memory[offset:offset + count] = payload
        else:
            payload = bytes(self.memory[offset:offset + count])
            ct.memmove(value, payload, count)
        self.transfers[f'{operation}_bytes'] += count
        self.transfers[f'{operation}_calls'] += 1

    def finish(self, host_counters):
        if build_record(Path(os.environ['ATLAS_RUST_NPU_MODEL'])) != self.before:
            self.errors.append('Penguin runner changed during execution')
        if (host_counters['launches'] != self.starts
                or host_counters['imem_words_written'] != self.imem_writes
                or host_counters['image_loads'] + host_counters['image_reuses'] != self.starts):
            self.errors.append('generated host counters differ from observed reset-entry I/O')
        if self.residency is not None:
            record = self.residency_record
            if (self.starts != len(self.residency['starts'])
                    or self.imem_writes != record['imem_words']['resident']
                    or host_counters['image_loads'] != record['image_loads']):
                self.errors.append('observed instruction residency differs from the published schedule')
        report = dict(launches=self.starts, totals=dict(self.totals), host_transfers=dict(self.transfers),
                      host_counters=host_counters, observed_imem_write_bytes=self.imem_writes * 4,
                      errors=self.errors, runner=self.before)
        (self.output / 'runtime.json').write_text(json.dumps(report, indent=2) + '\n')
        if self.errors:
            raise ValueError(f'Penguin deployment failed: {self.errors[:3]}')
        with (self.output / 'launches.jsonl').open() as stream:
            report['utilization'] = summarize((json.loads(line)['stats'] for line in stream), self.useful)
        (self.output / 'runtime.json').write_text(json.dumps(report, indent=2) + '\n')
        return report


def _archive(path, rows, prefix):
    # Integer signedness does not change raw FP8 carrier bits.
    storage = {'bf16': ('uint16',), 'f32': ('float32', 'uint32'), 'i64': ('int64',),
               'i32': ('int32',), 'i8': ('uint8', 'int8'), 'u8': ('uint8',), 'bool': ('bool',)}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {f'{prefix}_{r["index"]}' for r in rows}:
            raise ValueError(f'{prefix} inventory differs from publication')
        result = []
        for row in sorted(rows, key=lambda r: r['index']):
            value = archive[f'{prefix}_{row["index"]}']
            if (list(value.shape) != row['type']['shape'] or value.nbytes != row['bytes']
                    or str(value.dtype) not in storage.get(row['type']['dtype'], ())):
                raise ValueError(f'{prefix} type or size differs from publication')
            result.append(value.tobytes(order='C'))
    return result


def replay(application, inputs_path, expected_path, out, *, mutation_byte=0, mutation_mask=1):
    application, out = Path(application).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((application / 'manifest.json').read_text())
    hashes = {}
    for name, expected in manifest['stage_artifacts'].items():
        member = (application / name).resolve()
        if not member.is_relative_to(application):
            raise ValueError('publication member leaves application directory')
        hashes[str(member)] = expected
    hashes.update({str(application / 'manifest.json'): digest(application / 'manifest.json'),
                   str(Path(inputs_path).resolve()): digest(inputs_path),
                   str(Path(expected_path).resolve()): digest(expected_path)})
    check_hashes(hashes)
    deployment = json.loads((application / 'deployment.json').read_text())
    if deployment.get('paging') or deployment.get('resident') or deployment.get('state_inputs'):
        raise ValueError('Penguin replay supports only the authored reset-entry application')
    inputs = _archive(inputs_path, deployment['inputs'], 'input')
    expected = _archive(expected_path, deployment['outputs'], 'output')
    if not inputs or not 0 <= mutation_byte < len(inputs[0]) or not 1 <= mutation_mask <= 255:
        raise ValueError('mutation must change one byte of the first public input')
    images, plans = {}, {}
    for row in deployment['provider']['images']:
        member = application / row['path']
        raw = member.read_bytes()
        identity = sha256(raw).hexdigest()
        if identity != row['sha256'] or str(member) not in hashes:
            raise ValueError('device image is not authenticated by publication')
        plan_path = member.with_name('execution_plan.json')
        if str(plan_path) not in hashes:
            raise ValueError('device image plan is not authenticated by publication')
        images[identity] = raw
        plans[identity] = json.loads(plan_path.read_text())
    library_path, build = build_library(application.parent, out)
    library = ct.CDLL(str(library_path))
    library.model_counter.argtypes, library.model_counter.restype = [ct.c_uint], ct.c_uint64
    library.model_bind.restype = library.model_run.restype = ct.c_int
    base, size = deployment['window']['address'], deployment['window_required_bytes']
    window = FixedWindow(base, (size + 4095) // 4096 * 4096)
    records = {}
    try:
        for label in ('original', 'mutated'):
            folder = out / label
            folder.mkdir()
            ct.memset(base, 0xa5, size)
            for row in deployment['inputs']:
                raw = inputs[row['index']]
                if label == 'mutated' and row['index'] == 0:
                    changed = bytearray(raw)
                    changed[mutation_byte] ^= mutation_mask
                    raw = bytes(changed)
                ct.memmove(row['address'], raw, len(raw))
            parameters = deployment['parameters']
            raw = (application / parameters['path']).read_bytes()
            if len(raw) != parameters['bytes'] or sha256(raw).hexdigest() != parameters['sha256']:
                raise ValueError('parameter inventory differs')
            ct.memmove(parameters['address'], raw, len(raw))
            del raw
            immutable = [*deployment['inputs'], parameters]
            before = [sha256(ct.string_at(r['address'], r['bytes'])).hexdigest() for r in immutable]
            with PersistentRunner(Path(os.environ['ATLAS_RUST_NPU_MODEL']), folder / 'model-server') as launcher:
                runtime = PenguinRuntime(deployment, images, plans, folder / 'execution', launcher)
                library.model_bind.argtypes = [type(callback) for callback in runtime.callbacks]
                status = library.model_bind(*runtime.callbacks)
                if status == 0:
                    status = library.model_run()
                counters = {name: library.model_counter(index) for index, name in
                            enumerate(('image_loads', 'image_reuses', 'imem_words_written', 'launches'))}
                execution = runtime.finish(counters)
            if status:
                raise ValueError('native driver failed or launch counts disagree')
            planned = sum(c.get('launches_per_invocation', 0) for c in deployment['calls'])
            if execution['launches'] != planned:
                raise ValueError('executed launches differ from the published application')
            if ct.string_at(base, runtime.tile_extent) != bytes([0xa5]) * runtime.tile_extent:
                raise ValueError('host wrote the tile window outside the device I/O callbacks')
            if before != [sha256(ct.string_at(r['address'], r['bytes'])).hexdigest() for r in immutable]:
                raise ValueError('application changed immutable input or parameter bytes')
            outputs = []
            for row in deployment['outputs']:
                actual = ct.string_at(row['address'], row['bytes'])
                reference = expected[row['index']]
                (folder / f'output_{row["index"]}.bin').write_bytes(actual)
                outputs.append(dict(index=row['index'], exact=actual == reference,
                                    sha256=sha256(actual).hexdigest(), expected_sha256=sha256(reference).hexdigest(),
                                    mismatched_bytes=sum(a != b for a, b in zip(actual, reference, strict=True))))
            records[label] = dict(execution=execution, outputs=outputs, immutable_buffers_unchanged=True)
            (folder / 'result.json').write_text(json.dumps(records[label], indent=2) + '\n')
            exact = all(r['exact'] for r in outputs)
            if exact != (label == 'original'):
                raise ValueError(f'{label}: expected exact original outputs and a rejected one-byte mutation')
    finally:
        window.close()
    check_hashes(hashes)
    report = dict(schema='atlas.penguin-published-application.v1', status='PASS',
                  scope='Native host driver plus Penguin device execution; no ELF link or F2 claim',
                  sources=hashes, host_build=build, cases=records,
                  mutation=dict(input_index=0, byte_offset=mutation_byte, xor_mask=mutation_mask),
                  implementation_sha256=digest(Path(__file__)))
    (out / 'replay.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
