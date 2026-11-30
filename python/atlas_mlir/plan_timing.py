"""Device timing of a measured deployment's executed launches, run by path in the model checker's interpreter.

  plan_timing.py dump ROOT DUMP CHECKER CHECKER_ARGS...
      Run the shipped checker on ROOT's bundle and, for its positive case, keep every launched program and the 4 KiB
      pages of its bound DRAM prefix that differ from the prefix's dominant fill byte, plus the launch accounting.
  plan_timing.py time ATLAS_ROOT MODEL_ROOT DUMP OUT CURVE [LINK_HZ EFFICIENCY WIDTH_BITS]
      Time each kept launch on the npu_model checkout MODEL_ROOT (authenticated against its pin) with the CURVE memory
      model, at a raw serial-link point when LINK_HZ, EFFICIENCY, and the declared link width are given
      (dma-ddr-serial-tandem) and with the local DDR path otherwise, and write
      OUT/application-device-cost.json (atlas.application_device_cost.v1).
  plan_timing.py onchip-host KIT OUT STARTS
      Count the linked on-chip application in Spike and check all output bytes.
  plan_timing.py onchip ATLAS_ROOT MODEL_ROOT DUMP OUT ATLAS_CLOCK_HZ LATENCY_CYCLES
      Use the target's fixed on-chip model scenario without a serial link, at the Atlas clock the target declares.

The dump replays once; each scenario then times the same launches. The record carries the deployment's identity so
retained_plan_cost.price_deployment can refuse timings of another application.
"""
import importlib.util
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

PAGE = 4096


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def dump(root, out, checker_path, checker_args):
    root, out = Path(root), Path(out)
    bundle = Path(checker_args[checker_args.index('--bundle') + 1])
    application, retained = bundle / 'application', root / 'compiled/application'
    manifest_bytes = (application / 'manifest.json').read_bytes()
    if manifest_bytes != (retained / 'manifest.json').read_bytes():
        raise SystemExit('checker bundle and retained compiled application differ')
    manifest = json.loads(manifest_bytes)
    artifacts = {}
    for member in ('selected-plan.json', 'deployment.json', 'source-request.json'):
        value = digest(application / member)
        if value != digest(retained / member) or manifest['stage_artifacts'].get(member) != value:
            raise SystemExit('application artifact identity changed: ' + member)
        artifacts[member] = value
    spec = importlib.util.spec_from_file_location('plan_timing_checker', checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    original = checker.run_case

    def run_case(label, *args, **kwargs):
        if label != 'positive':
            return original(label, *args, **kwargs)
        import numpy as np
        from atlas_mlir_native import application_cost
        from atlas_mlir_native.application_cost import estimate_compiled_application

        class Deferred:
            device_cycles = dma_load_bytes = dma_store_bytes = 0
            device_clock_hz = 1

            def to_record(self):
                return {'schema': 'atlas.program_estimate.deferred'}

        def keep(binary, inventory, *, pages, **unused):
            (((base, payload),),) = (pages,)
            folder = Path(binary).parent
            (folder / 'input.bin').unlink()
            data = np.frombuffer(payload, dtype=np.uint8)
            fill = int(np.bincount(data, minlength=256).argmax())
            whole = len(data) // PAGE * PAGE
            runs = []
            for index in np.flatnonzero((data[:whole].reshape(-1, PAGE) != fill).any(axis=1)).tolist():
                if runs and runs[-1][0] + runs[-1][1] == index * PAGE:
                    runs[-1][1] += PAGE
                else:
                    runs.append([index * PAGE, PAGE])
            if whole < len(data) and (data[whole:] != fill).any():
                runs.append([whole, len(data) - whole])
            with (folder / 'input.pages').open('wb') as stream:
                for offset, length in runs:
                    stream.write(payload[offset:offset + length])
            (folder / 'launch.json').write_text(json.dumps(dict(
                base=base, prefix_bytes=len(payload), fill=fill, runs=runs,
                input_sha256=sha256(payload).hexdigest(), inventory=str(inventory),
                inventory_sha256=digest(inventory))) + '\n')
            return Deferred()

        application_cost.estimate_program = keep
        functional = sys.modules['functional_runtime']
        runtime_type = functional.FunctionalModelRuntime
        results = []
        execution_launches = []

        def replay(timed_runtime):
            instances = []

            class Captured(timed_runtime):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    instances.append(self)

            functional.FunctionalModelRuntime = Captured
            try:
                results.append(original(label, *args, **kwargs))
            finally:
                functional.FunctionalModelRuntime = runtime_type
            if len(instances) != 1:
                raise ValueError('expected exactly one emitted application replay')
            execution_launches.extend(instances[0].launches)
            return instances[0]

        record = estimate_compiled_application(out, replay=replay, runtime_type=runtime_type,
                                               memory_model={}, max_cycles=1)
        record['execution_launches'] = execution_launches
        record['candidate_identity'] = dict(
            application_manifest_sha256=sha256(manifest_bytes).hexdigest(), artifacts=artifacts,
            bundle_manifest_sha256=digest(bundle / 'manifest.json'),
            bound_window_sha256=digest(bundle / 'window.bin'), request_digest=manifest['request_digest'])
        (out / 'application-launches.json').write_text(json.dumps(record, indent=2) + '\n')
        return results[0]

    checker.run_case = run_case
    sys.argv = [str(checker_path), *checker_args]
    return checker.main()


def _time_launch(task):
    from atlas_mlir_native.program_cost import estimate_program, launch_cycle_bound
    launch, execution, curve, service = task
    meta = json.loads((launch / 'launch.json').read_text())
    raw, payload, at = (launch / 'input.pages').read_bytes(), bytearray([meta['fill']]) * meta['prefix_bytes'], 0
    for offset, length in meta['runs']:
        payload[offset:offset + length] = raw[at:at + length]
        at += length
    if at != len(raw) or sha256(payload).hexdigest() != meta['input_sha256']:
        raise SystemExit('rebuilt input differs from the replayed DRAM prefix')
    estimate = estimate_program(launch / 'program.bin', Path(meta['inventory']), memory_model=curve,
                                trace_path=os.devnull, pages=((meta['base'], bytes(payload)),),
                                max_cycles=launch_cycle_bound(execution['instructions'], curve, service),
                                max_instructions=execution['instructions'], link_service=service)
    if estimate.inventory_sha256 != meta['inventory_sha256']:
        raise SystemExit('variant inventory changed since the replay')
    return estimate


def _time_launch_batch(tasks, model_root):
    from atlas_mlir.exactness.model_runtime import authenticate_model
    rows = [(index, _time_launch(task)) for index, task in tasks]
    # Authentication must cover the sources imported in each timing worker.
    authenticate_model(Path(model_root).resolve())
    return rows


def time(atlas_root, model_root, dump_dir, out, curve_path=None, link_hz=None, efficiency=None, width_bits=None, *,
         onchip=None):
    sys.path[:0] = [str(Path(atlas_root) / 'python'), str(model_root)]
    from atlas_mlir.exactness.model_runtime import authenticate_model

    dump_dir, out = Path(dump_dir), Path(out)
    record = json.loads((dump_dir / 'application-launches.json').read_text())
    launches = sorted(dump_dir.glob('launch-[0-9][0-9][0-9][0-9][0-9]'))
    if (len(launches) != record['starts'] or len(launches) != len(record['launches'])
            or len(launches) != len(record['execution_launches'])):
        raise SystemExit('dump does not hold one kept launch per start')
    curve = onchip if onchip is not None else json.loads(Path(curve_path).read_text())
    service = None if link_hz is None else dict(placement='dma-ddr-serial-tandem', clock_hz=int(link_hz),
                                                width_bits=int(width_bits), protocol_efficiency=efficiency)
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(launch, execution, curve, service) for launch, execution in
             zip(launches, record['execution_launches'])]
    if len(tasks) >= 8:
        # Launches have independent reset state. Bound fan-out because the link
        # scenarios are already separate concurrent processes. Reassemble in
        # publication order, including repeated launches and their accounting.
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context('spawn')) as pool:
            indexed = list(enumerate(tasks))
            middle = (len(tasks) + 1) // 2
            batches = [indexed[:middle], indexed[middle:]]
            futures = [pool.submit(_time_launch_batch, batch, model_root) for batch in batches]
            rows = [row for _, row in sorted(pair for future in futures for pair in future.result())]
    else:
        rows = list(map(_time_launch, tasks))
    clocks = {row.device_clock_hz for row in rows}
    if len(clocks) != 1:
        raise SystemExit('launches have inconsistent device clocks')
    # Serial launches authenticate here; parallel batches authenticate in each worker.
    if len(tasks) < 8:
        authenticate_model(Path(model_root).resolve())
    timed = dict(schema='atlas.application_device_cost.v1',
                 scope='device execution only; host and publication timing required separately',
                 launches=[row.to_record() for row in rows], device_cycles=sum(row.device_cycles for row in rows),
                 device_clock_hz=clocks.pop(), starts=record['starts'],
                 imem_words_written=record['imem_words_written'], host_transfer_bytes=record['host_transfer_bytes'],
                 dma_load_bytes=sum(row.dma_load_bytes for row in rows),
                 dma_store_bytes=sum(row.dma_store_bytes for row in rows),
                 candidate_identity=record['candidate_identity'])
    if onchip is None:
        from npu_model.configs.hardware.default import DefaultHardwareConfig
        timed['dma_beat_bytes'] = DefaultHardwareConfig().dma_beat_bytes
    if onchip is not None:
        timed['placement'] = 'onchip'
    (out / 'application-device-cost.json').write_text(json.dumps(timed, indent=2) + '\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['dump'] and len(sys.argv) > 4:
        raise SystemExit(dump(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if sys.argv[1:2] == ['time'] and len(sys.argv) in (7, 10):
        raise SystemExit(time(*sys.argv[2:]))
    if sys.argv[1:2] == ['onchip-host'] and len(sys.argv) == 5:
        from atlas_mlir_native.onchip_profile import profile
        profile(*sys.argv[2:4], launches=int(sys.argv[4]))
        raise SystemExit(0)
    if sys.argv[1:2] == ['onchip'] and len(sys.argv) == 8:
        time(*sys.argv[2:6], onchip=dict(frequencyGHz=int(sys.argv[6]) / 1_000_000_000,
                                        fixed_latency_cycles=int(sys.argv[7])))
        raise SystemExit(0)
    raise SystemExit(__doc__)
