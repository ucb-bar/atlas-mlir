"""Bind authenticated invocations and execute the existing model checker."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .deploy import Gate, Refusal, check_hashes, digest, safe_path

# The exactness checker this atlas-mlir ships (README.md there); qualified_native_dot.* are bound by its qualification.
CHECKER = Path(__file__).resolve().with_name('exactness')
CHECKER_FILES = ('check_model.py', 'functional_runtime.py', 'model_runtime.py', 'qualified_native_dot.py',
                 'qualified_native_dot.c', 'sources.py')
# The checker's declared Atlas interfaces, under toolchain.data_root().
CHECKER_INTERFACES = ('tools/check_program_decode.py', 'tools/check_variant_inventory.py', 'tools/model_instructions.py',
                      'docs/selected-variant-inventory.json')


@dataclass(frozen=True)
class SessionInvocation:
    """The typed, authenticated inputs and independent evaluator of an assembled session."""

    program: Path
    inputs: tuple[tuple[str, tuple[int, ...], bytes], ...]
    source_hashes: dict[str, str]
    evaluator: Path

    def verify(self, manifest):
        check_hashes(self.source_hashes)
        if (str(self.program) not in self.source_hashes
                or manifest.get('mixed_sha256') != self.source_hashes[str(self.program)]
                or str(self.evaluator) not in self.source_hashes):
            raise Refusal('session identity differs from the compiled application')
        program = _json(self.program)
        if program.get('inputs_sha256') != [hashlib.sha256(raw).hexdigest() for _, _, raw in self.inputs]:
            raise Refusal('session input bytes differ from the compiled program')
        return program


def _json(path):
    return json.loads(safe_path(path).read_text())


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')


def _member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise Refusal('unsafe artifact member')
    from atlas_mlir_native.reference_eval.source_io import checked_path
    return safe_path(checked_path(root / relative))


def _archive(path):
    import numpy as np
    with np.load(safe_path(path), allow_pickle=False) as archive:
        return {name: value.copy() for name, value in archive.items()}


def prepare_binding(context):
    """Reuse compiler binding with original raw inputs and a packaging clock."""
    from atlas_mlir_native.deployment_platform import bind_deployment_payloads

    out = context['out']
    application = out / 'compiled' / 'application'
    manifest = _json(application / 'manifest.json')
    artifacts = manifest.get('stage_artifacts', {})
    if not artifacts or 'deployment.json' not in artifacts:
        raise Refusal('verified application artifact inventory missing')
    check_hashes({str(_member(application, name)): expected for name, expected in artifacts.items()})
    deployment = _json(application / 'deployment.json')
    if deployment.get('schema') != 'merlin.onchip_deployment.v1' or deployment.get('paging'):
        raise Refusal('only a complete nonpaged onchip deployment is supported')
    if session := context.get('session_invocation'):
        session.verify(manifest)
        inputs = session.inputs
    else:
        source = context['authored_export']
        source.verify_unchanged()
        inputs = [(row.dtype.lower(), row.shape, row.read_bytes()) for row in source.fixtures[0].inputs]
    if sorted(row['index'] for row in deployment['inputs']) != list(range(len(inputs))):
        raise Refusal('source and deployment input indices differ')
    payloads = {}
    for row in deployment['inputs']:
        dtype, shape, raw = inputs[row['index']]
        if (dtype, list(shape), len(raw)) != (row['type']['dtype'], row['type']['shape'], row['bytes']):
            raise Refusal('source input type or size differs from deployment')
        payloads[row['path']] = raw
    for row in deployment.get('state_inputs', []):
        if (row.get('role') != 'persistent_state_input'
                or row.get('state_mode') != 'read_only'
                or row.get('initialization') != 'captured'):
            raise Refusal('deployment binding supports only captured read-only state')
        name = row.get('path')
        if (not isinstance(name, str) or not name.startswith('handoff/state/')
                or name in payloads or artifacts.get(name) != row.get('sha256')):
            raise Refusal('captured state payload inventory differs from deployment')
        raw = _member(application, name).read_bytes()
        if (type(row.get('bytes')) is not int or len(raw) != row['bytes']
                or hashlib.sha256(raw).hexdigest() != row.get('sha256')):
            raise Refusal('captured read-only state bytes changed')
        payloads[name] = raw
    if deployment.get('parameters'):
        row = deployment['parameters']
        path = _member(application, row['path'])
        if len(path.read_bytes()) != row['bytes'] or digest(path) != row['sha256']:
            raise Refusal('compiled immutable parameter bytes changed')
        payloads[row['path']] = path.read_bytes()
    # The resident arena is the compiler's published image of its resident loads, linked as one read-only load.
    for row in [deployment['resident']] if deployment.get('resident') else []:
        path = _member(application, row['path'])
        if len(path.read_bytes()) != row['bytes'] or digest(path) != row['sha256']:
            raise Refusal('compiled resident arena bytes changed')
        payloads[row['path']] = path.read_bytes()
    # The compile published the deploy's clock; the kit records only that one.
    if deployment['provider'].get('sys_clk_freq_hz') != context['settings']['clock_hz']:
        raise Refusal('compiled host clock differs from the deploy clock')
    # Keep the verified publication unchanged; the arithmetic checker consumes that original deployment.
    platform = copy.deepcopy(deployment)
    platform['provider']['sys_clk_freq_hz'] = context['settings']['clock_hz']
    generated = bind_deployment_payloads(platform, payloads)
    return dict(deployment=deployment, platform_deployment=platform,
                payloads=payloads, generated=generated)


def _reference(context, deployment):
    root = context['reference']
    record = _json(root / 'reference.json')
    if (record.get('status') != 'EXPECTED'
            or record.get('compiler_arithmetic_or_emitted_program_inputs') is not False
            or digest(root / 'expected.npz') != record.get('expected_sha256')):
        raise Refusal('independent source reference authentication missing')
    if session := context.get('session_invocation'):
        if (record.get('mode') != 'independent_checkpoint'
                or record.get('implementation_sha256') != {session.evaluator.name: digest(session.evaluator)}):
            raise Refusal('session requires its bound independent checkpoint evaluator')
    elif record.get('ordinary_framework_kernels_called') is not False:
        raise Refusal('independent source reference authentication missing')
    else:
        source = context['authored_export']
        if record.get('mode') != 'source_export' or record.get('inventory') != source.inventory:
            raise Refusal('reference authenticated export inventory differs')
        binding = str(context['authored_capture_binding'])
        if record.get('export_capture_binding_sha256') != context['authored_hashes'][binding]:
            raise Refusal('reference authenticated capture binding differs')
    values = _archive(root / 'expected.npz')
    rows = deployment['outputs']
    if not rows or set(values) != {f"output_{row['index']}" for row in rows}:
        raise Refusal('reference must cover every deployment output exactly once')
    expected_hashes = []
    storage = {'bf16': 'uint16', 'f32': 'uint32', 'i64': 'int64', 'i32': 'int32', 'u8': 'uint8', 'bool': 'bool'}
    import hashlib
    import numpy as np
    nonzero = False
    for row in rows:
        value = values[f"output_{row['index']}"]
        declared = record.get('outputs', {}).get(f"output_{row['index']}", {})
        if (str(value.dtype) != storage.get(row['type']['dtype'])
                or list(value.shape) != row['type']['shape'] or value.nbytes != row['bytes']
                or declared.get('shape') != list(value.shape)
                or declared.get('dtype') != str(value.dtype)):
            raise Refusal('reference output type or size differs from deployment')
        raw = value.tobytes(order='C')
        nonzero |= bool(np.count_nonzero(value))
        expected_hashes.append(dict(name=row['id'], role=row['role'], bytes=len(raw),
                                    sha256=hashlib.sha256(raw).hexdigest()))
    rules = context['out'] / 'target-rules.json'
    if not rules.is_file() or digest(rules) != record.get('target_rules_sha256'):
        raise Refusal('reference target rules identity differs')
    if not nonzero:
        raise Refusal('all-zero independent reference refuses coverage')
    return record, expected_hashes


def bind(context):
    """Publish a checker bundle without modifying the verified application."""
    prepared = prepare_binding(context)
    deployment = prepared['deployment']
    record, expected_hashes = _reference(context, deployment)
    objects = context.get('objects', {})
    if not objects.get('measurements') or not objects.get('hashes'):
        raise Refusal('measured host objects required before binding')
    check_hashes(objects['hashes'])
    from .deployment_link import host_fit
    from merlin.common.cache import place, write_artifact

    host_fit(objects, deployment, prepared['generated']['handoff/window.bin'])
    bundle = context['out'] / 'bundle'
    bundle.mkdir(exist_ok=False)
    application = context['out'] / 'compiled/application'
    manifest = _json(application / 'manifest.json')
    hashes = dict(objects['hashes'])
    # Copy only compiler-authenticated members; never traverse a source tree.
    for name, expected in {**manifest['stage_artifacts'], 'manifest.json': digest(application / 'manifest.json')}.items():
        source = _member(application, name)
        destination = _member(bundle / 'application', name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        place(source, destination)
        if digest(destination) != expected:
            raise Refusal('application changed while binding')
        hashes[str(source)] = expected
    bundle_members = list(manifest['stage_artifacts'])
    selected_members = ['application/' + name for name in bundle_members + ['manifest.json']]
    for name, data in prepared['generated'].items():
        selected_members.append(name)
        destination = _member(bundle, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_artifact(destination, data)
        measured = objects.get('generated')
        if measured and (safe_path(measured) / Path(name).name).is_file():
            if (safe_path(measured) / Path(name).name).read_bytes() != data:
                raise Refusal('platform artifact differs from measured object inputs')
    selected_members.append('window.bin')
    place(bundle / 'handoff/window.bin', bundle / 'window.bin')
    for row in deployment['inputs'] + deployment.get('state_inputs', []):
        selected_members.append(row['path'])
        destination = _member(bundle, row['path'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(prepared['payloads'][row['path']])
    reference = bundle / 'reference'
    reference.mkdir()
    source_reference = context['reference']
    for name in ('reference.json', 'expected.npz'):
        source = source_reference / name
        hashes[str(source)] = digest(source)
        (reference / ('source-reference.json' if name == 'reference.json' else name)).write_bytes(source.read_bytes())
    from atlas_mlir_native import reference_eval
    session = context.get('session_invocation')
    evaluator_root = session.evaluator.parent if session else Path(reference_eval.__file__).parent
    members = {'expected.npz': digest(reference / 'expected.npz'),
               'source-reference.json': digest(reference / 'source-reference.json')}
    if not record.get('implementation_sha256'):
        raise Refusal('independent evaluator implementation identity missing')
    for name, expected in record['implementation_sha256'].items():
        source = _member(evaluator_root, name)
        if digest(source) != expected:
            raise Refusal('independent evaluator source changed')
        destination = _member(reference / 'evaluator', name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        members['evaluator/' + name] = expected
        hashes[str(source)] = expected
    _write(reference / 'reference.json', dict(record, evaluator_members=members))
    _write(bundle / 'binding.json', dict(settings=context['settings'],
        source_application_manifest_sha256=digest(application / 'manifest.json'),
        original_deployment_sha256=digest(application / 'deployment.json'),
        platform_deployment=prepared['platform_deployment'], objects_receipt_sha256=digest(objects['receipt'])))
    scope = ('authenticated checkpoint session' if session else 'unchanged authenticated source export fixture zero')
    bundle_manifest = dict(deployment=deployment, scope=scope + '; no hardware claim',
        expected_hashes=expected_hashes, window_sha256=digest(bundle / 'window.bin'),
        binding_sha256=digest(bundle / 'binding.json'))
    if math := context.get('authored_host_math'):
        archive = math['archives']['x86']
        path = safe_path(archive['path'])
        (bundle / 'host-math.a').write_bytes(path.read_bytes())
        if digest(bundle / 'host-math.a') != archive['sha256']:
            raise Refusal('native host-math archive changed before binding')
        bundle_manifest['host_math'] = dict(functions=math['functions'], archive_sha256=archive['sha256'],
                                     policy_sha256=math['policy_sha256'])
        hashes[str(path)] = archive['sha256']
        selected_members.append('host-math.a')
    if session:
        program = session.verify(manifest)
        groups = program['phase_outputs']
        if (set(groups) != {'prefill', 'decode'} or not all(groups.values())
                or sorted(groups['prefill'] + groups['decode']) != sorted(row['index'] for row in deployment['outputs'])):
            raise Refusal('session phases must cover the deployed outputs exactly once')
        selected = program.get('mutation_input')
        if not isinstance(selected, str) or not selected:
            raise Refusal('session requires one bound decode token input')
        bundle_manifest.update(phases=groups, mutation_input=selected)
        mutation_input(bundle_manifest)
    _write(bundle / 'manifest.json', bundle_manifest)
    selected_members += ['reference/reference.json', 'binding.json', 'manifest.json']
    selected_members += ['reference/' + name for name in members]
    for name in selected_members:
        path = _member(bundle, name)
        hashes[str(path)] = digest(path)
    if session:
        hashes.update(session.source_hashes)
    else:
        source = context['authored_export']
        source.verify_unchanged()
        hashes.update({str(_member(source.root, name)): item['sha256'] for name, item in source.inventory.items()})
        hashes.update(context['authored_hashes'])
    rules = context['out'] / 'target-rules.json'
    hashes[str(rules)] = digest(rules)
    context.update(bundle=bundle, deployment=bundle, bound_hashes=hashes)


def _case(bundle, output, label, record, deployment):
    if (record.get('case') != label or record.get('bind_status') != 0 or record.get('run_status') != 0
            or record.get('launch_count', 0) <= 0 or record.get('total_instructions', 0) <= 0
            or record.get('public_buffers_hashed_at_published_addresses') is not True
            or record.get('immutable_buffers_unchanged') is not True):
        raise Refusal('executed model case evidence missing')
    dma = record.get('dma', {})
    if (dma.get('bounds_checked_before_execution') is not True
            or any(dma.get('commands', {}).get(name, 0) <= 0 for name in ('load', 'store'))):
        raise Refusal('executed bounded DMA evidence missing')
    runtime = _member(output / label, record['runtime_path'])
    if digest(runtime) != record['runtime_sha256']:
        raise Refusal('model runtime evidence changed')
    if _json(output / label / 'result.json') != record:
        raise Refusal('case receipt differs from checker receipt')
    rows = {row['index']: row for row in deployment['hash_ranges']}
    if len(record['outputs']) != len(rows) or {row['index'] for row in record['outputs']} != set(rows):
        raise Refusal('executed case must check every public output')
    expected = _archive(bundle / 'reference/expected.npz')
    import hashlib
    mismatched = False
    checked_files = [runtime, output / label / 'result.json']
    for row in record['outputs']:
        declared = rows[row['index']]
        path = _member(output / label, row['path'])
        checked_files.append(path)
        raw = path.read_bytes()
        reference = expected[f"output_{row['index']}"].tobytes(order='C')
        differences = sum(a != b for a, b in zip(raw, reference, strict=True))
        mismatched |= bool(differences)
        if (row['name'] != declared['id'] or row['address'] != declared['address']
                or len(raw) != declared['bytes'] or row['bytes'] != len(raw)
                or digest(path) != row['sha256']
                or hashlib.sha256(reference).hexdigest() != row['expected_sha256']
                or row['mismatched_bytes'] != differences or row['exact'] != (differences == 0)):
            raise Refusal('executed output evidence differs from bound bytes')
    if (record.get('result') != ('MISMATCH' if mismatched else 'EXACT')
            or (label == 'positive' and mismatched) or (label == 'negative' and not mismatched)):
        raise Refusal('case result differs from executed output bytes')
    if mismatched:
        first = record.get('first_mismatch', {})
        declared = rows.get(first.get('output_index'))
        if declared is None:
            raise Refusal('mutation mismatch output is undeclared')
        actual_row = next(row for row in record['outputs'] if row['index'] == declared['index'])
        raw = _member(output / label, actual_row['path']).read_bytes()
        reference = expected[f"output_{declared['index']}"].tobytes(order='C')
        offset = first.get('byte_offset', -1)
        if (not 0 <= offset < len(raw) or raw[offset] == reference[offset]
                or first.get('address') != declared['address'] + offset
                or first.get('actual_byte') != raw[offset]
                or first.get('expected_byte') != reference[offset]):
            raise Refusal('mutation mismatch location differs from executed bytes')
    return checked_files


def mutation_input(manifest):
    selected = manifest.get('mutation_input')
    rows = [row for row in manifest['deployment']['inputs']
            if (row['id'] == selected if selected is not None else row['index'] == 0)]
    if len(rows) != 1:
        raise Refusal('negative requires exactly one bound mutation input')
    return rows[0]


def _sign_offset(bundle, deployment, row):
    """Byte offset of the most significant byte of the first nonzero input element, or None."""
    from math import prod
    start = row['address'] - deployment['window']['address']
    data = (bundle / 'window.bin').read_bytes()[start:start + row['bytes']]
    size = row['bytes'] // max(1, prod(row['type']['shape']))
    first = next((i for i in range(0, len(data), size) if any(data[i:i + size])), None)
    return None if first is None else first + size - 1


def checker_inputs():
    """The shipped checker, its Atlas support root and qualification directory, and every file it reads, hashed.

    Refuses when a file is missing, when ATLAS_CHECKER_QUALIFICATION is unset, and when ATLAS_MODEL_CHECKER
    (the retired path to an external checker) is set, even to an empty value, so no other checker can gate a deploy.
    """
    from .toolchain import ToolchainError, data_root
    if 'ATLAS_MODEL_CHECKER' in os.environ:
        raise Refusal('ATLAS_MODEL_CHECKER is retired: deploy runs the checker atlas-mlir ships in '
                      f'{CHECKER}; unset it')
    qualification_value = os.environ.get('ATLAS_CHECKER_QUALIFICATION')
    if not qualification_value:
        raise Refusal('exactness checker qualification unavailable: set ATLAS_CHECKER_QUALIFICATION to the directory '
                      'with qualification.json and memory-qualification.json')
    qualification = safe_path(qualification_value)
    try:
        atlas = data_root()
    except ToolchainError as error:
        raise Refusal(str(error)) from error
    files = ([CHECKER / name for name in CHECKER_FILES] + [atlas / name for name in CHECKER_INTERFACES]
             + [qualification / name for name in ('qualification.json', 'memory-qualification.json')])
    for path in files:
        if not safe_path(path).is_file():
            raise Refusal(f'exactness checker input missing: {path}')
    return CHECKER / 'check_model.py', atlas, qualification, {str(path): digest(path) for path in files}


def checker_environment(environment):
    env = dict(environment)
    roots = [env[key] for key in ('ATLAS_NPU_MODEL_ROOT', 'ATLAS_MODEL_CHECKER_PYTHONPATH', 'PYTHONPATH')
             if env.get(key)]
    if roots:
        env['PYTHONPATH'] = os.pathsep.join(roots)
    return env


def exact(context):
    """Run both cases and retain the checker PASS plus all bound identities."""
    checker, atlas, qualification, inputs = checker_inputs()
    hashes = {**context['bound_hashes'], **inputs}
    check_hashes(hashes)
    output = context['out'] / 'exact'
    receipt = context['out'] / 'check.json'
    if output.exists() or receipt.exists():
        raise Refusal('model checker receipt must be fresh')
    interpreter_command = os.environ.get('ATLAS_MODEL_CHECKER_PYTHON', sys.executable)
    interpreter = safe_path(Path(interpreter_command).resolve(strict=True))
    hashes[str(interpreter)] = digest(interpreter)
    environment = checker_environment(os.environ)
    # The checker's mutation flips bit 7 of the first byte of the selected input with a nonzero low seven bits. When that
    # reaches no output (a low mantissa bit), the one retry flips the sign of the first nonzero element instead. The
    # checker writes no receipt when it refuses, so its log line is the only signal of that case.
    manifest = _json(context['bundle'] / 'manifest.json')
    deployment, input_row = manifest['deployment'], mutation_input(manifest)
    sign = _sign_offset(context['bundle'], deployment, input_row)
    for retry in (False, True):
        output.mkdir()
        # Preserve the virtual environment selected by the executable path.
        command = [str(interpreter_command), str(checker), '--bundle', str(context['bundle']),
                   '--out', str(output), '--receipt', str(receipt), '--atlas-root', str(atlas),
                   '--qualification', str(qualification), *(['--flip-offset', str(sign)] if retry else [])]
        with (context['out'] / 'exact.log').open('w') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        check_hashes(hashes)
        if (retry or not completed.returncode or sign is None
                or 'negative byte flip did not influence a declared output' not in (context['out'] / 'exact.log').read_text()):
            break
        output.rename(context['out'] / 'exact-first-flip')
        (context['out'] / 'exact.log').rename(context['out'] / 'exact-first-flip.log')
    if completed.returncode:
        raise Refusal('bound model execution refused; see ' + str(context['out'] / 'exact.log'))
    record = _json(receipt)
    if record.get('checker_sha256') != hashes[str(checker)] or record.get('bundle_manifest_sha256') != digest(context['bundle'] / 'manifest.json'):
        raise Refusal('checker or bundle identity differs from execution receipt')
    checked_files = []
    for label in ('positive', 'negative'):
        checked_files += _case(context['bundle'], output, label, record[label], deployment)
    if groups := manifest.get('phases'):
        mismatches = {row['index'] for row in record['negative']['outputs'] if not row['exact']}
        if not mismatches or not mismatches <= set(groups['decode']):
            raise Refusal('the decode mutation must change only decode outputs')
        record['phases'] = {name: dict(positive='EXACT', negative='MISMATCH' if name == 'decode' else 'EXACT',
                                      outputs=indices) for name, indices in groups.items()}
        _write(receipt, record)
    pin = 'b97b2f5a97e432141c4ef8504bec396651d77a8f'
    identity = record.get('model_checkout', {})
    if (record.get('model_revision') != pin or record.get('backend') != 'qualified_native'
            or identity.get('revision') != pin or identity.get('clean') is not True
            or identity.get('status_porcelain') != ''):
        raise Refusal('qualified pinned model identity missing')
    expected_images = [{key: row[key] for key in ('path', 'sha256', 'bytes')}
                       for row in deployment['provider']['images']]
    if record.get('instruction_images') != expected_images:
        raise Refusal('executed instruction image identities differ')
    build = record['build']
    if _json(output / 'host-build.json') != build:
        raise Refusal('host build receipt differs')
    handoff = context['bundle'] / 'application/handoff'
    for name, key in [('capsule_combined.c', 'generated_source_sha256'),
                      ('capsule_combined.h', 'generated_header_sha256'),
                      ('deployment_adapter.h', 'adapter_header_sha256')]:
        if digest(handoff / name) != build.get(key):
            raise Refusal('executed generated host source identity differs')
    phases = _json(handoff / 'abi.json').get('host_phases', [])
    if {row['native']: digest(_member(handoff, row['native'])) for row in phases} != build.get('host_phases', {}):
        raise Refusal('executed merlin.c host phase identity differs')
    if math := context.get('authored_host_math'):
        if build.get('host_math_archive_sha256') != math['archives']['x86']['sha256']:
            raise Refusal('executed native host-math archive identity differs')
    if digest(output / 'model-shim.c') != build.get('shim_sha256'):
        raise Refusal('executed model shim identity differs')
    library = output / 'application.so'
    if digest(library) != build['library_sha256']:
        raise Refusal('executed application library changed')
    flip = record['byte_flip']
    original = (context['bundle'] / 'window.bin').read_bytes()
    offset = flip['window_byte_offset']
    input_start = input_row['address'] - deployment['window']['address']
    if (flip.get('input_index') != input_row['index'] or flip.get('input_name') != input_row['id']
            or not input_start <= offset < input_start + input_row['bytes']
            or flip.get('input_byte_offset') != offset - input_start
            or flip.get('address') != deployment['window']['address'] + offset):
        raise Refusal('executed mutation is outside the bound input')
    changed = bytearray(original)
    changed[offset] ^= flip['xor_mask']
    import hashlib
    if (flip['xor_mask'] != 128 or flip['before_byte'] != original[offset]
            or flip['after_byte'] != changed[offset]
            or flip['window_before_sha256'] != hashlib.sha256(original).hexdigest()
            or flip['window_after_sha256'] != hashlib.sha256(changed).hexdigest()
            or flip['input_before_sha256'] != hashlib.sha256(original[input_start:input_start + input_row['bytes']]).hexdigest()
            or flip['input_after_sha256'] != hashlib.sha256(changed[input_start:input_start + input_row['bytes']]).hexdigest()
            or _json(output / 'negative-byte-flip.json') != flip):
        raise Refusal('executed mutation identity differs from bound input')
    checked_files += [library, output / 'model-shim.c', output / 'host-build.json',
                      output / 'negative-byte-flip.json']
    for path in checked_files:
        hashes[str(path)] = digest(path)
    context['checker_qualification'] = qualification
    hashes[str(receipt)] = digest(receipt)
    gate = Gate(receipt=receipt, hashes=hashes)
    gate.verify()
    return gate
