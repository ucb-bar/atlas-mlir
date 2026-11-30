"""Choose a deployment's ordered K launch schedule by complete-plan cost on the declared target.

Every deploy selects before it builds. The baseline launches four K tile pairs, consumes them, then launches the next
four ("grouped"); the alternative launches pair j+4 as soon as pair j is consumed ("rolled", the cost candidate
original.single.original+rolled-k-launch). The alternative replaces the baseline only when all of these hold:

- both schedules deploy as measurement builds (ATLAS_HOST_PHASES=1) and emit different programs;
- each is measured: host STATUS, CLEAR, BIND, and phase instructions on the simulated board (Spike), and device
  time of every executed launch on the qualified npu_model with the target's declared DDR curve, once on the local
  DDR path and once at each sampled raw serial-link point (every clock scenario of the target's serial_tl clock
  domain, 10, 25, 50, and 100 MHz today, and the declared nominal);
- Merlin's complete-plan comparison of the two retained_plan_cost prices is dominant for the alternative over the
  declared link range, and selects it at every sampled point;
- both hold at the lower and the upper declared host CPI observation. Cost is affine in CPI, so the choice then
  holds at every CPI between them; the DDR carriers have no CPI calibration of their own;
- modeled complete-plan dominance at the declared serial-link operating points and efficiency corners;
  no claim at other clocks or for physical performance. The tandem device time is a backpressured integer-edge
  model. One representative of each required payload-service cell fixes its device schedule; the shared comparator
  bounds the serialized host term over that cell, including its interior. Missing cells keep the baseline.

On chip, Spike counts the single linked JTAG ELF, and npu_model times it at the Atlas clock the target gives the
on-chip carrier with the atlas.dma resource's fixed-latency scenario. The same comparison must select the alternative
at every corner of the declared host CPI and per-direction copy calibration. The target declares no JTAG upload rate,
so the price excludes external JTAG time and external transfers may not grow. A bench-staged plan is priced as the sum of its steps, each one linked ELF: every
step must be priced, and its device term is known only when every step launched the same images on the same bytes as
the baseline's, so it cancels. Each release, and every step of a staged release, must keep external JTAG transaction
geometry with no longer ELF loads. A tie with the baseline at any corner keeps the baseline. An alternative is dropped only when both its device programs and its host programs
equal an earlier plan's, so a host-only plan is priced. A blocked plan, identical programs, a refused measurement, an
unknown price anywhere, or a comparison that does not select the alternative keeps the baseline. The decision and its
evidence are written to OUT/plan-selection.json.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path

BASELINE = 'original.single.original'
ROLLED = 'original.single.original+rolled-k-launch'
# The plain deploy's roster after the baseline: grouped/rolled schedule identities, each one codegen
# option away from the baseline. ADOPT rule: see decide().
ALTERNATIVES = (ROLLED,)


def link_scenarios():
    """The raw serial-link points in whole MHz, every clock scenario the target's serial_tl clock domain declares, and
    the timing scenarios: the local DDR path, each point at full efficiency, and the declared nominal clock and
    efficiency (named after the points at or below the nominal clock)."""
    from atlas_mlir_native.plan_cost import cost_resources

    clocks = cost_resources()['link']['clock_hz']
    if any(hz % 1_000_000 for hz in clocks.values()):
        raise ValueError('serial-link clock scenarios must be whole MHz')
    points = tuple(sorted({hz // 1_000_000 for hz in clocks.values()}))
    nominal = clocks['nominal'] // 1_000_000
    return points, ('device', *(f'link-{mhz}' for mhz in points if mhz <= nominal), 'link-nominal',
                    *(f'link-{mhz}' for mhz in points if mhz > nominal))


POINTS_MHZ, SCENARIOS = link_scenarios()
CPI = ('lower', 'upper')
ONCHIP_RULE = ('An alternative replaces the baseline only if paired geometry shows no growth in JTAG transfers in the '
               'kit or in any staged step, in the measurement builds and in both releases, and the on-chip price (a '
               'staged kit: the sum of every step) wins at every host CPI and input/output copy-rate corner, strictly '
               'at both ends of each range. No JTAG upload rate is declared, so the inferred time advantage assumes '
               'monotone external JTAG service.')


def _tandem_guarantee(points):
    if points is None:
        clocks = 'the declared serial-link operating points'
    else:
        unit, scale = ('Hz', 1) if any(hz % 1_000_000 for hz in points) else ('MHz', 1_000_000)
        labels = [str(hz // scale) for hz in points]
        values = ', '.join(labels[:-1]) + ' and ' + labels[-1] if len(labels) > 1 else labels[0]
        clocks = f'{values} {unit} serial-link clocks'
    return (f'modeled complete-plan dominance at {clocks} and declared efficiency corners; '
            'no claim at other clocks or for physical performance')


def decide(prices, roster=(BASELINE, *ALTERNATIVES), *, onchip=False):
    """prices[observation][scenario][identity] is a CompletePlanCostRange or None; return the selection record.

    An observation is one carrier and one corner of its calibration. An alternative
    replaces the baseline only when, at every observation, Merlin's comparison of the whole roster over the declared
    link range is dominant for it, and the comparison at every sampled serial-link point selects it too. An unknown
    price anywhere, or no observation at all, selects nothing, so the baseline stays.
    """
    from merlin.compiler.planning.complete_plan_cost import compare_complete_plan_costs

    rule = ONCHIP_RULE
    if not onchip:
        from atlas_mlir_native.plan_cost import cost_resources

        points = cost_resources()['link']['operating_points_hz']
        guarantee = _tandem_guarantee(points)
        rule = ('an alternative replaces the baseline only if, for every declared DDR carrier at the lower and the upper '
                'declared host CPI, the declared-range comparison is dominant for it, every sampled serial-link point '
                f'selects it, and the required service cells prove {guarantee}; otherwise the baseline')
    comparisons, winners = {}, set()
    scenarios = ('device',) if onchip else SCENARIOS
    for observation in sorted(prices):
        for scenario in scenarios:
            row = prices[observation].get(scenario, {})
            decision = compare_complete_plan_costs(tuple((identity, row.get(identity)) for identity in roster))
            comparisons[f'{observation}/{scenario}'] = decision
            proven = scenario != 'device' or decision['status'] == 'dominant' and _strict(decision)
            winners.add(decision['selected_identity'] if proven else None)
    (winner,) = winners if len(winners) == 1 else (None,)
    summary = {key: dict(status=value['status'], selected=value['selected_identity'])
               for key, value in comparisons.items()}
    record = dict(selected=winner if winner not in (None, BASELINE) else BASELINE, reason='complete-plan comparison',
                  rule=rule, comparisons=summary, evidence=comparisons)
    if not onchip and record['selected'] != BASELINE:
        from .plan_range import prove
        range_winner, proof = (None, {}) if points is None else prove(prices, roster)
        record.update(sampled_selection=winner, range_comparisons=proof)
        if range_winner != winner:
            record.update(selected=BASELINE, reason=f'required service cells do not prove {guarantee}')
        else:
            record['reason'] = guarantee
    return record


def _strict(decision):
    # An alternative is proven only where the baseline costs strictly more at both ends of the range; a tie keeps
    # the baseline whatever the identities' order.
    if decision['selected_identity'] == BASELINE:
        return True
    plans = [decision['scenarios'][end]['plans'][BASELINE]['regret_seconds'] for end in ('lower', 'upper')]
    return all(regret['numerator'] > 0 for regret in plans)


def baseline(reason):
    return dict(selected=BASELINE, reason=reason)


@contextmanager
def _host_phases(enabled):
    previous = os.environ.get('ATLAS_HOST_PHASES')
    if enabled:
        os.environ['ATLAS_HOST_PHASES'] = '1'
    else:
        os.environ.pop('ATLAS_HOST_PHASES', None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('ATLAS_HOST_PHASES', None)
        else:
            os.environ['ATLAS_HOST_PHASES'] = previous


def _images(directory):
    manifest = json.loads((directory / 'compiled/application/manifest.json').read_text())
    return [row['binary_sha256'] for row in manifest['segments']]


def _staged(directory):
    kit = directory / 'kit'
    return not (kit / 'chip.elf').is_file() and 'staged' in json.loads((kit / 'manifest.json').read_text())


def _staged_members(kit):
    # The staged kit's plan regions and member reader, authenticated by its SHA256SUMS.
    from .chiprunner.composed import load_plan
    manifest, _, bound = load_plan(kit)
    return manifest['composed']['regions'], lambda name: sha256(bound(name).read_bytes()).hexdigest()


def _staged_images(kit):
    # Every step's device programs, in plan order.
    regions, digest = _staged_members(kit)
    return [[digest(image['program']) for image in region.get('images', [])] for region in regions]


def _host_programs(directory):
    # The host code a plan runs: the linked kit ELF, or every staged step's ELF in plan order.
    kit = directory / 'kit'
    if (kit / 'chip.elf').is_file():
        return [sha256((kit / 'chip.elf').read_bytes()).hexdigest()]
    regions, digest = _staged_members(kit)
    return [digest(region['elf']) if 'elf' in region else None for region in regions]


def device_curve():
    from atlas_mlir_native.plan_cost import cost_resources
    return cost_resources()['device_memory']


def _run_logged(command, log, environment):
    # A failed measurement step names its log's last lines, so the selection record says why it kept the baseline.
    with log.open('w') as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
    if completed.returncode:
        tail = ' | '.join(log.read_text(errors='replace').splitlines()[-12:])
        raise ValueError(f'{log.name} exit {completed.returncode}: {tail}')


def measure(directory):
    """Spike host counts and npu_model device timings of one measured deployment."""
    from atlas_mlir_native.plan_cost import cost_resources, profile_ddr_program
    from .deployment_gate import checker_compiler, checker_inputs

    cost = directory / 'cost'
    cost.mkdir()
    status = json.loads((directory / 'deploy-status.json').read_text())
    onchip = status['transport'] == 'jtag'
    if onchip and _staged(directory):
        # Each step is one linked ELF; the composed simulator runs them in plan order on Spike and the device model.
        from atlas_mlir_native.onchip_profile import staged_profile
        from atlas_mlir_native.plan_cost import onchip_copy_calibration

        settings = status['settings']
        for carrier in settings['carriers']:
            if onchip_copy_calibration(cost_resources(), carrier, settings['clock_hz']) is None:
                raise ValueError('the on-chip target clock or carrier has no copy calibration')
        _atlas_clock(settings['carriers'])
        manifest = json.loads((directory / 'compiled/application/manifest.json').read_text())
        return dict(steps=staged_profile(directory / 'kit', cost / 'staged'), clock_hz=settings['clock_hz'],
                    target_identity=manifest['target_identity'])
    if not onchip:
        host = profile_ddr_program(directory / 'kit', cost / 'spike', spike_profiles_tool=None,
                                   timeout_seconds=1190).to_record()
    checker, atlas, qualification, _ = checker_inputs()
    interpreter = os.environ.get('ATLAS_MODEL_CHECKER_PYTHON', sys.executable)
    environment = os.environ.copy()
    extra = environment.get('ATLAS_MODEL_CHECKER_PYTHONPATH')
    if extra:
        environment['PYTHONPATH'] = extra + os.pathsep + environment.get('PYTHONPATH', '')
    # -P: the script's own folder (atlas_mlir) must not shadow top-level modules the checker imports.
    script = str(Path(__file__).with_name('plan_timing.py'))
    flip = json.loads((directory / 'check.json').read_text())['byte_flip']['input_byte_offset']
    # The checker runs on a private copy of the reviewed record the gate resolves, never on the source, which is
    # rechecked after timing; the measurement keeps the record's digest.
    compiler, _, record_sha256 = checker_compiler(qualification)
    snapshot = cost / 'qualification'
    snapshot.mkdir()
    for name in ('qualification.json', 'memory-qualification.json'):
        (snapshot / name).write_bytes((qualification / name).read_bytes())
    sources = (qualification / 'qualification.json', snapshot / 'qualification.json')

    def unchanged():
        if any(sha256(path.read_bytes()).hexdigest() != record_sha256 for path in sources):
            raise ValueError('the native qualification changed during measurement')
    unchanged()
    command = [interpreter, '-B', '-P', script, 'dump', str(directory), str(cost / 'dump'), str(checker),
               '--bundle', str(directory / 'bundle'), '--out', str(cost / 'dump-check'),
               '--receipt', str(cost / 'dump-check.json'), '--atlas-root', str(atlas),
               '--qualification', str(snapshot), '--flip-offset', str(flip), '--compiler', str(compiler)]
    (cost / 'dump-check').mkdir()
    _run_logged(command, cost / 'dump.log', environment)
    unchanged()
    model_root = Path(os.environ['ATLAS_NPU_MODEL_ROOT']).resolve(strict=True)
    if onchip:
        from atlas_mlir_native.plan_cost import onchip_copy_calibration

        settings = status['settings']
        clock = settings['clock_hz']
        for carrier in settings['carriers']:
            if onchip_copy_calibration(cost_resources(), carrier, clock) is None:
                raise ValueError('the on-chip target clock or carrier has no copy calibration')
        atlas_hz = _atlas_clock(settings['carriers'])
        launch_record = json.loads((cost / 'dump/application-launches.json').read_text())
        _run_logged([interpreter, '-B', '-P', script, 'onchip-host', str(directory / 'kit'),
                     str(cost / 'spike'), str(launch_record['starts'])], cost / 'spike.log', environment)
        host = json.loads((cost / 'spike/host-counts.json').read_text())
        measured = cost / 'device'
        _run_logged([interpreter, '-B', '-P', script, 'onchip', str(atlas), str(model_root), str(cost / 'dump'),
                     str(measured), str(atlas_hz), str(cost_resources()['dma']['fixed_latency_cycles'])],
                    cost / 'device.log', environment)
        unchanged()
        return dict(host=host, device={'device': json.loads((measured / 'application-device-cost.json').read_text())},
                    qualification_sha256=record_sha256)

    declared = device_curve()
    # The checker's model checkout (the EXACT gate authenticates it against its pin) holds the declared curve.
    curve = model_root / declared['curve']
    if sha256(curve.read_bytes()).hexdigest() != declared['sha256']:
        raise ValueError('the model checker\'s DDR curve differs from the declared target curve')
    link = cost_resources()['link']
    width = str(link['bits_per_link_cycle'])
    points = {'device': ()}
    for mhz in POINTS_MHZ:
        points[f'link-{mhz}'] = (str(mhz * 1_000_000), '1', width)
    points['link-nominal'] = (str(link['clock_hz']['nominal']), str(link['protocol_efficiency']['nominal']), width)

    def time(scenario):
        _run_logged([interpreter, '-B', '-P', script, 'time', str(atlas), str(model_root), str(cost / 'dump'),
                     str(cost / scenario), str(curve), *points[scenario]], cost / f'{scenario}.log', environment)
        return scenario, json.loads((cost / scenario / 'application-device-cost.json').read_text())

    with ThreadPoolExecutor(len(SCENARIOS)) as pool:
        device = dict(pool.map(time, points))
        from fractions import Fraction
        import math
        from .plan_range import cells, service
        sample = device['device']
        numerator = sample['dma_beat_bytes'] * sample['device_clock_hz']
        covered = {math.ceil(Fraction(numerator * 8, int(args[0]) * link['bits_per_link_cycle'])
                             / Fraction(args[1])) for args in points.values() if args}
        extra = []
        for name, low, high, rate in cells(sample['device_clock_hz'], sample['dma_beat_bytes']):
            if int(name.split('-')[1]) not in covered:
                points[name] = (*service(rate), width)
                extra.append(name)
        device.update(pool.map(time, extra))
    unchanged()
    return dict(host=host, device=device, qualification_sha256=record_sha256)


def _atlas_clock(carriers):
    """The one Atlas clock the target declares for these carriers; refuses when it declares none or several."""
    from atlas_mlir_native.soc import clock_hz

    clocks = {clock_hz('atlas', carrier) for carrier in carriers}
    if len(clocks) != 1 or None in clocks:
        raise ValueError('the target declares no single Atlas clock for the on-chip carriers')
    return clocks.pop()


def price(directory, measured):
    """Complete-plan prices of one measured deployment, by target observation and scenario."""
    from atlas_mlir_native.plan_cost import _DECLARATION
    from atlas_mlir_native.retained_plan_cost import price_deployment

    document = json.loads(_DECLARATION.read_text())
    if 'steps' in measured or measured['device']['device'].get('placement') == 'onchip':
        from atlas_mlir_native.retained_plan_cost import price_staged

        prices = {}
        for name, corner, clock in _onchip_corners(measured):
            if 'steps' not in measured:
                value = price_deployment(directory, device=measured['device']['device'], host=measured['host'],
                                         dma_placement='onchip', **corner)
            elif not measured.get('device_cancelled'):
                value = None  # a step's device term differs from the baseline's and is not timed
            else:
                value = price_staged([step['host'] for step in measured['steps']], clock_hz=clock,
                                     target_identity=measured['target_identity'], device_cycles=0, **corner)
            prices[name] = {'device': value}
        return prices
    carriers = [row['id'] for row in document['carriers'] if row['placement'] == 'ddr']
    if not carriers:
        raise ValueError('the target declares no DDR carrier')
    prices = {}
    for carrier in carriers:
        for cpi in CPI:
            for scenario in SCENARIOS:
                placement = 'local-ddr' if scenario == 'device' else 'dma-ddr-serial-tandem'
                prices.setdefault(f'{carrier}/{cpi}', {})[scenario] = price_deployment(
                    directory, device=measured['device'][scenario], host=measured['host'], carrier=carrier,
                    dma_placement=placement, allow_target_extrapolation=True, cpi=cpi)
    from .plan_range import complete_prices
    for carrier in carriers:
        for cpi in CPI:
            def cell_price(scenario):
                return price_deployment(directory, device=measured['device'][scenario], host=measured['host'],
                    carrier=carrier, dma_placement='dma-ddr-serial-tandem', allow_target_extrapolation=True, cpi=cpi)
            prices[f'{carrier}/{cpi}'].update(complete_prices(measured, cell_price))
    return prices


def _onchip_corners(measured):
    """(name, corner, clock) of every on-chip price observation: each declared on-chip carrier at the lower and upper
    host CPI and copy observations."""
    from atlas_mlir_native.plan_cost import _DECLARATION

    document = json.loads(_DECLARATION.read_text())
    clock = measured['clock_hz'] if 'steps' in measured else measured['device']['device']['device_clock_hz']
    for carrier in (row['id'] for row in document['carriers'] if row['placement'] == 'onchip'):
        for cpi, input_rate, output_rate in product(CPI, CPI, CPI):
            corner = dict(carrier=carrier, cpi=cpi, copy_rates=(input_rate, output_rate))
            yield f'{carrier}/{cpi}/in-{input_rate}/out-{output_rate}', corner, clock


def _summary(identity, measured):
    if 'steps' in measured:
        hosts = [step['host'] for step in measured['steps']]
        def total(key):
            return sum(host[key] for host in hosts) if all(host.get(key) is not None for host in hosts) else None
        return dict(identity=identity, steps=len(hosts), device_term_cancels=measured.get('device_cancelled'),
                    **{key: total(key) for key in ('instructions', 'host_instructions_excluding_wait',
                                                   'clear_instructions', 'bind_instructions', 'imem_words_written',
                                                   'input_transfer_bytes', 'output_transfer_bytes')},
                    **{key: measured[key] for key in ('jtag_upload_bytes', 'jtag_dump_bytes') if key in measured})
    host, device = measured['host'], measured['device']
    copies = {key: host[key] for key in ('input_transfer_bytes', 'output_transfer_bytes') if key in host}
    return dict(identity=identity, host_instructions_excluding_wait=host['host_instructions_excluding_wait'],
                phase_instructions=dict(host['phase_instructions']), clear_instructions=host['clear_instructions'],
                bind_instructions=host['bind_instructions'], imem_words_written=host['imem_words_written'],
                device_cycles={scenario: row['device_cycles'] for scenario, row in device.items()},
                host_transfer_bytes=device['device']['host_transfer_bytes'],
                qualification_sha256=measured['qualification_sha256'], **copies)


KEPT = ('deploy-status.json', 'check.json', 'kit/chip.elf',
        'bundle/manifest.json', 'bundle/window.bin', 'bundle/binding.json',
        *(f'compiled/application/{name}.json' for name in ('manifest', 'selected-plan', 'deployment', 'source-request')),
        'cost/dump-check.json', 'cost/dump/application-launches.json', 'cost/dump.log',
        'cost/spike/host-counts.json', 'cost/qualification/qualification.json',
        *(f'cost/{scenario}/application-device-cost.json' for scenario in SCENARIOS),
        *(f'cost/{scenario}.log' for scenario in SCENARIOS))
# No on-chip receipt contract is adopted, so an on-chip candidate keeps only the records the decision read,
# including the EXACT receipt records that recheck_receipt reads (damaged ones too).
ONCHIP_KEPT = ('deploy-status.json', 'check.json', 'cost/spike/host-counts.json', 'cost/spike/profile.log',
               'cost/spike.log', 'cost/dump.log', 'cost/staged/steps.json',
               *(f'cost/{scenario}/application-device-cost.json' for scenario in SCENARIOS),
               *(f'cost/{scenario}.log' for scenario in SCENARIOS),
               'composed-check.json', 'kit/SHA256SUMS', 'kit/result.json', 'kit/manifest.json',
               'kit/qualification/check.json', 'kit/qualification/composed-check.json')


def recheck_receipt(out, kit, staged, *, transport='jtag'):
    """Recheck a packaged kit's authenticated EXACT receipt, after every read of the kit and before adoption.

    The kit must load in its production runner (composed.load_plan, ddr.plan for SPI, or kit_manifest.load), whose strict
    SHA256SUMS validation refuses a malformed, duplicate, or drifted entry and a missing bound member. The producer
    receipt (OUT/check.json, or a staged plan's OUT/composed-check.json), its kit copy, the digest the kit recorded at
    packaging (result.json, or the staged manifest's gate), and their SHA256SUMS lines must agree, and the receipt
    must still bind a positive EXACT and an executed negative MISMATCH.
    """
    from .chiprunner import composed, ddr, kit_manifest
    from .deploy import Gate, Refusal, digest
    from .deployment_gate import ComposedGate

    name, holder = ('composed-check.json', 'manifest.json') if staged else ('check.json', 'result.json')
    receipt, copy = out / name, kit / 'qualification' / name
    try:
        if transport == 'spi' and not staged:
            # Board kits use the production DDR loader, without JTAG configuration or bench tools.
            names = ddr.verify_kit(kit)
            ddr.plan(kit)
            ddr.plan(kit, 'negative/chip.elf')
            listed = {name: digest(kit / name) for name in names}
        elif transport == 'jtag':
            listed = composed.load_plan(kit)[1] if staged else kit_manifest.load(kit)['members']
        else:
            raise Refusal('unsupported receipt transport')
        record = json.loads((kit / holder).read_text())
        if staged:
            if record['staged']['gate']['receipt'] != 'qualification/' + name:
                raise Refusal('the staged kit names another receipt')
            expected = record['staged']['gate']['receipt_sha256']
        else:
            expected = record['exact_receipt_sha256']
        if (listed.get(holder) != digest(kit / holder)
                or not listed.get('qualification/' + name) == digest(copy) == digest(receipt) == expected):
            raise Refusal('the producer receipt, its kit copy, and the recorded digest differ')
        hashes = {str(receipt): expected}
        if staged:
            inventory = json.loads(receipt.read_text())['bundle_inventory']
            hashes[inventory] = digest(inventory)
        (ComposedGate if staged else Gate)(receipt, hashes).verify()
    except Exception as error:
        raise Refusal(f'EXACT receipt {receipt.name} of {out.name} refused on recheck: {error}') from error


def adoption_gate(out, kit, staged, gate=None):
    """Packaging's own kit validation, then the receipt recheck, on a kit in its final place.

    One ELF: deployment_kit.dry_preflight (strict inventory, required members, runner and checker dry runs on the
    positive and negative rungs). Staged: package_staged's runner plan load and, given the deployment's gate, its
    verification. Then recheck_receipt.
    """
    from .chiprunner import composed
    from .deploy import Refusal
    from .deployment_kit import dry_preflight

    try:
        if staged:
            try:
                composed.load_plan(kit)
            except (ValueError, KeyError) as error:
                raise Refusal('staged kit plan refused: ' + str(error)) from error
            if gate is not None:
                gate.verify()
        else:
            dry_preflight(kit, kit / 'bench/run_kit.py', kit / 'bench/check_rung.py')
        recheck_receipt(out, kit, staged)
    except Exception as error:
        raise Refusal(f'kit of {out.name} refused at the adoption gate: {error}') from error


def _cell_records(directory):
    from .plan_range import cells
    record = directory / 'cost/device/application-device-cost.json'
    if not record.is_file():
        return ()
    device = json.loads(record.read_text())
    if 'dma_beat_bytes' not in device:
        return ()
    return tuple(member for name, *_ in cells(device['device_clock_hz'], device['dma_beat_bytes'])
                 for member in (f'cost/{name}/application-device-cost.json', f'cost/{name}.log'))


def _prune(directory):
    # DDR receipt adoption only: keep the producer records and their named payloads, without a flag.
    _remove_unkept(directory, lambda: {*KEPT, *_cell_records(directory), *_ddr_payloads(directory)})


def _prune_onchip(directory):
    _remove_unkept(directory, lambda: set(ONCHIP_KEPT))


def _remove_unkept(directory, records):
    if directory.is_symlink():
        raise ValueError('cannot prune a linked directory')
    # Remove links before reading any receipt, including links at kept paths.
    visited, members = [], []
    for root, dirs, files in os.walk(directory, topdown=True, followlinks=False):
        root = Path(root)
        visited.append(root)
        for name in list(dirs):
            path = root / name
            if path.is_symlink():
                path.unlink()
                dirs.remove(name)
        for name in files:
            path = root / name
            if path.is_symlink():
                path.unlink()
            else:
                members.append(path)
    kept = records()
    for path in members:
        if path.relative_to(directory).as_posix() not in kept:
            path.unlink()
    for path in reversed(visited):
        if path != directory:
            try:
                path.rmdir()
            except OSError:
                pass


def _ddr_payloads(directory):
    # The payloads a DDR candidate's receipts name. A missing, truncated, or mistyped receipt names none, so the
    # static records stay for diagnosis and the checker refuses the incomplete candidate.
    def read(name):
        try:
            value = json.loads((directory / name).read_text())
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def paths(value, key):
        rows = value.get(key) if isinstance(value, dict) else None
        rows = rows if isinstance(rows, list) else []
        return [row['path'] for row in rows if isinstance(row, dict) and isinstance(row.get('path'), str)]

    check = read('check.json')
    kept = {'bundle/application/' + path for path in paths(check, 'instruction_images')}
    for record, execution in ((check, 'exact'), (read('cost/dump-check.json'), 'cost/dump-check')):
        for case in ('positive', 'negative'):
            kept.add(f'{execution}/{case}/execution/runtime.json')
            kept.update(f'{execution}/{case}/' + path for path in paths(record.get(case), 'outputs'))
    flip = check.get('byte_flip')
    flipped = flip.get('input_index') if isinstance(flip, dict) else None
    deployment = read('bundle/manifest.json').get('deployment')
    inputs = deployment.get('inputs') if isinstance(deployment, dict) else None
    for row in inputs if isinstance(inputs, list) else ():
        if (isinstance(row, dict) and flipped is not None and row.get('index') == flipped
                and isinstance(row.get('path'), str)):
            kept.add('bundle/' + row['path'])
    starts = read('cost/dump/application-launches.json').get('starts')
    # Launch folders are numbered from 0, so the first missing one ends a malformed count.
    for index in range(starts if type(starts) is int else 0):
        launch = f'cost/dump/launch-{index:05d}'
        if not (directory / launch).is_dir():
            break
        kept.update(f'{launch}/{name}' for name in ('program.bin', 'input.pages', 'launch.json', 'estimate.json'))
    return kept


def select(stages, context):
    """Measure both schedules of a deployment and return the selection record."""
    onchip = context['transport'] == 'jtag'
    work = context['out'] / 'plan-selection'
    work.mkdir()
    record = _measure_and_decide(stages, context, work)
    if record['selected'] != BASELINE:
        # Costing and pricing read the packaged kits, so every measured kit is checked after them: an on-chip kit by
        # the adoption gate, a DDR kit by its receipt recheck.
        try:
            for row in record['measured']:
                directory = work / row['identity']
                if onchip:
                    adoption_gate(directory, directory / 'kit', record.get('staged', False))
                else:
                    recheck_receipt(directory, directory / 'kit', False, transport=context['transport'])
        except Exception as error:
            record.update(baseline(str(error)))
    # Pruning follows the decision, so a candidate's incomplete records never stop the baseline from deploying.
    for directory in sorted(work.iterdir()):
        try:
            (_prune_onchip if onchip else _prune)(directory)
        except Exception as error:
            record = baseline(f'candidate records refused: {type(error).__name__}: {error}')
    return record


def _measure_and_decide(stages, context, work):
    from .deploy import deploy

    onchip = context['transport'] == 'jtag'
    measured, directories = {}, {}
    try:
        with _host_phases(True):
            for identity in (BASELINE, *ALTERNATIVES):
                directory = work / identity
                deploy(context['export'], out=directory, jtag=onchip, stages=stages.measuring(identity))
                status = json.loads((directory / 'deploy-status.json').read_text())
                if status['status'] != 'PACKAGED':
                    return baseline(f'{identity} measurement deployment is {status["status"]}')
                if not onchip and not (directory / 'kit/chip.elf').is_file():
                    return baseline('a staged deployment has no complete-plan DDR price')
                directories[identity] = directory
        staged = onchip and _staged(directories[BASELINE])
        if any(onchip and _staged(directory) != staged for directory in directories.values()):
            return baseline('a staged and a single-ELF plan have no common on-chip price')
        # An alternative that runs an earlier plan's device and host programs cannot differ in cost. One that keeps
        # the device programs and changes only host code is priced.
        images = {identity: _staged_images(directory / 'kit') if staged else _images(directory)
                  for identity, directory in directories.items()}
        programs = {identity: (images[identity], _host_programs(directory))
                    for identity, directory in directories.items()}
        roster = [BASELINE]
        for identity in ALTERNATIVES:
            if all(programs[identity] != programs[earlier] for earlier in roster):
                roster.append(identity)
        roster = tuple(roster)
        if len(roster) == 1:
            return baseline('every alternative runs the same device programs and host program as an earlier plan')
        directories = {identity: directories[identity] for identity in roster}
        if onchip:
            from atlas_mlir_native.onchip_profile import jtag_bytes, nonregression
            geometry = {i: stages.jtag_geometry(directories[i]) for i in roster}
            if any(not nonregression(geometry[BASELINE], geometry[i]) for i in roster[1:]):
                return dict(baseline('external JTAG transfer geometry does not establish non-regression'),
                            jtag_geometry=geometry)
        for identity, directory in directories.items():
            measured[identity] = stages.cost(directory)
            if onchip:
                uploaded, dumped = jtag_bytes(geometry[identity])
                measured[identity].update(jtag_upload_bytes=uploaded, jtag_dump_bytes=dumped)
        if staged:
            from atlas_mlir_native.onchip_profile import device_evidence_equal
            for identity in roster:
                measured[identity]['device_cancelled'] = all(
                    device_evidence_equal(measured[BASELINE]['steps'], measured[other]['steps']) for other in roster)
        if len({row.get('qualification_sha256') for row in measured.values()}) != 1:
            raise ValueError('the measured alternatives used different native qualifications')
        prices = {}
        for identity, directory in directories.items():
            for observation, scenarios in stages.price(directory, measured[identity]).items():
                for scenario, value in scenarios.items():
                    prices.setdefault(observation, {}).setdefault(scenario, {})[identity] = value
        record = decide(prices, roster, onchip=onchip)
        if onchip:
            # The release keeps the measured form, images, and geometry (deploy._jtag_release).
            record.update(jtag_geometry=geometry, staged=staged,
                          device_images={identity: images[identity] for identity in roster})
    except Exception as error:
        record = baseline(f'measurement refused: {type(error).__name__}: {error}')
    return dict(record, measured=[_summary(i, m) for i, m in measured.items()])
