"""Deploy an authenticated as-authored FP8 program through the Merlin OOT compiler."""

from hashlib import sha256
import json
import os

from .deploy import Refusal, check_hashes, digest, safe_path
from . import deployment_gate, deployment_link, deployment_kit, deployment_stages
from .toolchain import bin_dir, data_root


def deployment_design(profile):
    from merlin.contracts import load_design
    from merlin.oot import designs

    design = os.environ.get(designs.ENV)
    if not design:
        catalog, _ = designs.find('atlas', 'sims/fpga-sim.json')
        if catalog is None:
            raise Refusal('the Merlin Atlas design catalog is missing')
        design = catalog.parent.parent / 'spec'
    design = load_design(safe_path(design))
    if profile is not None:
        expected = load_design(safe_path(designs.root() / 'atlas/spec'))
        if design.sha256 != expected.sha256:
            raise Refusal('the Atlas design conflicts with the staged FireSim platform')
    return design


def tile_mapping(source):
    from atlas_mlir_native.tile_abi import MAPPINGS

    def arithmetic(key):
        policy = source.metadata.get(key)
        accumulate = policy.get('accumulate') if isinstance(policy, dict) else None
        mxu = accumulate.get('mxu') if isinstance(accumulate, dict) else None
        if not isinstance(mxu, str) or mxu not in MAPPINGS:
            raise Refusal(f'no Atlas MXU implements {key} accumulate.mxu {mxu!r}')
        return mxu

    selected = arithmetic('policy')
    if arithmetic('fx_policy') != selected:
        raise Refusal('export and FX policies disagree on accumulate.mxu')
    return MAPPINGS[selected]


def _check_contraction_units(calls, unit, mixed, qk_scales, chains=None):
    from atlas_mlir_native import dense_alias
    from atlas_mlir_native.authored_application import _DEVICE_BUILDERS
    from atlas_mlir_native.families import FAMILIES, QK_SCALE, family, vpu_family

    instructions = {row['key']: row['op'] for row in mixed['instructions']}
    families = {row.name for row in FAMILIES if row.placement == 'device'}
    if len(calls) != len(mixed['regions']):
        raise Refusal('published call count differs from placed regions')
    for index, (call, region) in enumerate(zip(calls, mixed['regions'], strict=True)):
        device = region['target'] == 'device'
        if call.get('context_index') != index or call.get('placement') != ('accelerator' if device else 'host'):
            raise Refusal('published call differs from its placed region')
        if 'members' in call and (not device or len(region['operations']) < 2):
            raise Refusal('unexpected chain members on a single call')
        if not device:
            continue
        if len(region['operations']) > 1:
            keys = tuple(region['operations'])
            if (not chains or keys not in chains or call.get('unit') != unit or call.get('launches_per_invocation') != 1
                    or call.get('members') != chains[keys] or 'family' in call):
                raise Refusal('published chain differs from its placed members or unit')
            continue
        key, = region['operations']
        op = instructions[key]
        row = family(op) or vpu_family(op)
        name = call.get('family')
        if name is not None and name not in families:
            raise Refusal(f'unknown published accelerator family {name!r}')
        if op == dense_alias.IMPLEMENTATION:
            if not (call.get('elided_sites') and call.get('source_buffer') in region['inputs']
                    and call.get('launches_per_invocation') == 0 and name is None and 'unit' not in call):
                raise Refusal('published view differs from its placed alias')
        elif row is QK_SCALE:
            if name != row.name or call.get('unit') != unit or key not in qk_scales:
                raise Refusal('published contraction differs from its placed fused operation')
            site, producer = qk_scales[key]
            if (not site or not producer or call.get('source_sites') != [site]
                    or call.get('fused_producer_site') != producer):
                raise Refusal('published contraction differs from its placed fused sites')
        elif row is not None and row.name in _DEVICE_BUILDERS:
            if name not in (None, row.name) or call.get('unit') != unit:
                raise Refusal('published contraction differs from its placed MXU or family')
        elif name is None or name in _DEVICE_BUILDERS or name == QK_SCALE.name or 'unit' in call:
            raise Refusal('published contraction has no matching placed operation')
        if 'fused_producer_site' in call and row is not QK_SCALE:
            raise Refusal('published contraction has an unexpected fused producer')


class AuthoredStages:
    bind = staticmethod(deployment_gate.bind)
    exact = staticmethod(deployment_gate.exact)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)

    def __init__(self, *, jtag=False, f2_pmu=False, profile=None):
        self.jtag = jtag
        self.f2_pmu = f2_pmu
        self.profile = profile
        self.design = deployment_design(profile)

    def admit(self, export, out):
        from atlas_mlir_native.export_loader import load_export

        source = load_export(export)
        tile_mapping(source)
        from atlas_mlir_native.authored_capture import capture_authored
        bundle = capture_authored(source, out / 'capture')
        return source, bundle, out

    def build(self, arguments):
        from atlas_mlir_native.authored_application import publish_application
        from atlas_mlir_native.mixed import compile_mixed
        from atlas_mlir_native.mixed_authored import _site
        from .deploy import board_settings
        from .deployment_pmu import deploy_memory

        source, bundle, out = arguments
        memory = deploy_memory(self.profile) if self.f2_pmu else None
        mixed = compile_mixed(bundle, out / 'compiled' / 'mixed', design=self.design, program='forward',
                              authored=True, policy_sha=source.metadata['policy_sha256'],
                              onchip=self.jtag, target_memory=memory, mapping=tile_mapping(source))
        adapter = mixed.adapter
        self.qk_scales = {key: (_site(op), _site(adapter.qk_scales[op]))
                          for key, op in adapter.nodes.items() if op in adapter.qk_scales}
        self.chains = {}
        for keys in adapter.chains:
            records = []
            for key in keys:
                op = adapter.nodes[key]
                site = _site(op)
                name = {'atlas.quantize_act': 'quantize_act', 'atlas.qlinear': 'qlinear', 'linalg.generic': 'relu'}[op.name]
                record = dict(family=name, source_sites=[site])
                if name == 'quantize_act':
                    record['reference_sites'] = [adapter.quantizer_reference_sites[site]]
                records.append(record)
            self.chains[keys] = records
        settings = board_settings('onchip' if self.jtag else 'ddr', f2_pmu=self.f2_pmu)
        publish_application(mixed, self.design, out / 'compiled' / 'application',
                            clock=settings['clock_hz'], binaries=bin_dir(),
                            runtime=data_root() / 'runtime', onchip=self.jtag,
                            target_memory=memory)

    def measure(self, context, arguments):
        from merlin.compiler.frontend import open_bundle
        from atlas_mlir_native.source_ops import Atlas

        source, root, out = arguments
        program = open_bundle(root, dialects=(Atlas,)).program('forward')
        binding = root.parent / 'source.json'
        binding_bytes = safe_path(binding).read_bytes()
        binding_sha = sha256(binding_bytes).hexdigest()
        record = json.loads(binding_bytes)
        mixed, application = out / 'compiled/mixed/program.json', out / 'compiled/application/manifest.json'
        compiled = json.loads(application.read_text())
        mixed_bytes = safe_path(mixed).read_bytes()
        mixed_sha = sha256(mixed_bytes).hexdigest()
        mixed_record = json.loads(mixed_bytes)
        capture_path = root / 'bundle.json'
        capture = safe_path(capture_path).read_bytes()
        if (record['source_files'] != source.inventory or record['bundle_sha256'] != sha256(capture).hexdigest()
                or mixed_record['source_sha256'] != record['bundle_sha256']
                or mixed_record['source_binding_sha256'] != binding_sha or compiled['mixed_sha256'] != mixed_sha):
            raise Refusal('authored capture drift between source and application')
        hashes = {str(binding): binding_sha, str(mixed): mixed_sha, str(application): digest(application),
                  str(capture_path): record['bundle_sha256']}
        hashes.update({str(program.directory / name): entry['sha256']
                       for name, entry in program.record['files'].items()})
        check_hashes(hashes)
        host_math = deployment_stages.authored_host_math(out, application.parent)
        if host_math:
            hashes.update(host_math['reference_hashes'])
        context.update(authored_export=source, authored_hashes=hashes, authored_host_math=host_math,
                       authored_capture_binding=binding)
        deployment_link.objects(context)

    def reference(self, context):
        from atlas_mlir_native.reference_eval.device import MODEL_REVISION
        from atlas_mlir_native.reference_eval.export_io import quantizer_sites
        from atlas_mlir_native.tile_abi import UNITS

        out = context['out']
        root = out / 'reference'
        rules = out / 'target-rules.json'
        unit = UNITS[tile_mapping(context['authored_export'])]
        selected = dict(reference_model='penguin-perfmodel', reference_model_revision=MODEL_REVISION, numerics='rtl',
                        k_order='ascending-k32',
                        selected_unit=unit, execution='host', silu='merlin-host-math-v1',
                        contraction_readout='pow2-rne-bias-trunc',
                        host_order={
                            'default': 'lexicographic-f32',
                            'aten.conv2d.default': 'lexicographic-f32',
                            'aten.conv2d.padding': 'lexicographic-f32',
                            'aten.layer_norm.default': 'lexicographic-f32',
                            'aten.native_layer_norm.default': 'lexicographic-f32',
                        })
        deployment = json.loads((out / 'compiled/application/deployment.json').read_text())
        mixed = json.loads((out / 'compiled/mixed/program.json').read_text())
        _check_contraction_units(deployment['calls'], unit, mixed, self.qk_scales, self.chains)
        source = context['authored_export']
        binding = context['authored_capture_binding']
        calls = [member for call in deployment['calls'] for member in call.get('members', [call])]
        sites = {site: call['family'] for call in calls if call.get('family') not in (None, 'quantize_act', 'qlinear')
                 for site in call.get('source_sites', ())}
        sites.update({site: family for call in deployment['calls']
                      for site, family in call.get('source_families', {}).items()})
        quantizers = [call for call in calls if call.get('family') == 'quantize_act']
        if quantizers:
            check_hashes(context['authored_hashes'])
            source.verify_unchanged()
            atlas = json.loads(binding.read_text())['adapter']['atlas']
            captured = atlas['quantizer_reference_sites']
            serialized = set(quantizer_sites(source.graph_path).values())
            if len(captured) != len(serialized) or set(captured.values()) != serialized:
                raise Refusal('authenticated activation quantizers differ from the serialized export')
            for call in quantizers:
                source_site, = call['source_sites']
                reference_site = captured.get(source_site)
                if reference_site is None or call['reference_sites'] != [reference_site] or reference_site in sites:
                    raise Refusal('selected activation quantizer differs from its authenticated reference site')
                sites[reference_site] = 'quantize_act'
        folds = {site: call['repeated_permutation'] for call in deployment['calls']
                 if 'repeated_permutation' in call for site in call['source_sites']}
        repeated_permutations = {fold['site']: fold['axes'] for fold in folds.values()}
        if folds:
            selected['device_repeat_reshape_permutations'] = {site: fold['site'] for site, fold in folds.items()}
        if sites or repeated_permutations:
            selected['device_source_sites'] = sites | dict.fromkeys(repeated_permutations, 'permute')
        maps = {site: call['source_operand_maps'] for call in deployment['calls'] if 'source_operand_maps' in call
                for site in call.get('source_sites', ())}
        if maps:
            selected['device_source_operand_maps'] = maps
        literals = {site: call['source_literal'] for call in deployment['calls'] if 'source_literal' in call
                    for site in call.get('source_sites', ())}
        if literals:
            selected['device_source_literals'] = literals
        permutations = {site: call['permutation'] for call in deployment['calls'] if 'permutation' in call
                        for site in call['source_sites']}
        if permutations or repeated_permutations:
            selected['device_permutations'] = permutations | repeated_permutations
        concat_axes = {site: call['concat_axis'] for call in deployment['calls'] if 'concat_axis' in call
                       for site in call['source_sites']}
        if concat_axes:
            selected['device_concat_axes'] = concat_axes
        affine_views = {site: geometry for call in deployment['calls']
                        for site, geometry in call.get('affine_views', {}).items()}
        if affine_views:
            selected['device_affine_views'] = affine_views
        repeats = {site: call['repeat_input_shape'] for call in deployment['calls'] if 'repeat_input_shape' in call
                   for site in call['source_sites']}
        if repeats:
            selected['device_repeat_reshape_inputs'] = repeats

        gather_maps = {site: call['source_gather_map'] for call in deployment['calls']
                       if call.get('family') == 'static_gather' for site in call['source_sites']}
        if gather_maps:
            atlas = json.loads(binding.read_text())['adapter']['atlas']
            if any(atlas.get('static_gathers', {}).get(site, {}).get('mapping') != axes
                   for site, axes in gather_maps.items()):
                raise Refusal('published gather maps differ from the authenticated capture')
            selected['device_gather_maps'] = gather_maps
        if math := context['authored_host_math']:
            check_hashes(math['reference_hashes'])
            selected['host_math'] = math['reference']
        rules.write_text(json.dumps(selected, indent=2) + '\n')
        source.verify_unchanged()
        deployment_stages.evaluate_authored(source.root, rules, root, out / 'reference.log',
                                            binding, context['authored_hashes'][str(binding)])
        if math:
            check_hashes(math['reference_hashes'])
        source.verify_unchanged()
        context['reference'] = root

    def objects(self, context):
        return deployment_link.with_simulation_objects(context)
