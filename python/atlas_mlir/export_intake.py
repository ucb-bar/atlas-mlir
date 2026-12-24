"""Saved export intake for authored deployment."""
from __future__ import annotations


def admit_input_dtype(dtype):
    """Admit one fixture input in its own declared dtype; capture never casts it."""
    if dtype.startswith('F8'):
        raise ValueError('float8 fixture input conversion is unqualified')


def wrapper_prefix(fx_sites, export_sites):
    """The single module prefix p (empty or ending in '.') with every FX site == p + an export site."""
    candidates = None
    for name in fx_sites:
        found = {name[:len(name) - len(site)] for site in export_sites
                 if name.endswith(site) and (len(name) == len(site) or name[len(name) - len(site) - 1] == '.')}
        candidates = found if candidates is None else candidates & found
    if not candidates or len(candidates) != 1:
        raise ValueError(f'FX native sites do not determine one export wrapper prefix: {sorted(candidates or [])}')
    return candidates.pop()


def load_inputs(case):
    """Read the positional inputs of one fixture."""
    import torch

    inputs = []
    for record in case.inputs:
        admit_input_dtype(record.dtype)
        tensor = torch.from_numpy(record.to_numpy().copy())
        if record.dtype == 'BF16':
            tensor = tensor.view(torch.bfloat16)
        inputs.append(tensor)
    return inputs


def load_saved_program(bundle):
    """Load an authenticated FX program and its original positional fixture inputs."""
    from .torchao import activate
    import torch

    activate()
    # Saved native-FP8 programs name the exporter's custom operators.
    import exporter.atlas_fx_ops  # noqa: F401
    bundle.verify_unchanged()
    program = torch.export.load(bundle.graph_path)
    inputs = load_inputs(bundle.fixtures[0])
    args, kwargs = torch.utils._pytree.tree_unflatten(inputs, program.call_spec.in_spec)
    if kwargs or any(not isinstance(item, torch.Tensor) for item in args):
        raise ValueError('capture requires flat positional tensor inputs')
    program._atlas_saved_program_path = bundle.graph_path
    program._atlas_saved_program_sha256 = bundle.inventory['fx/model.pt2']['sha256']
    program._atlas_export_dir = bundle.export_dir
    program._atlas_export_prefix = wrapper_prefix(
        bundle.metadata['fx_manifest'].get('native_fp8', {}).get('sites', []), bundle.metadata['policy']['sites'])
    return program, tuple(args)
