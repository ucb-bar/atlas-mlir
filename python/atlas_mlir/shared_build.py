"""Give the first fixture's lowered program and images to the later fixtures of one deploy.

Fixtures of one export differ in their inputs and outputs, and mostly not in their program. A later fixture takes the
build of the first one only when everything that decides it is equal by digest. A value that a capture baked into its
program shows there as another program, and that fixture is then built alone.
"""
import json
from multiprocessing import parent_process
import os
from pathlib import Path
import shutil
import sys
import time

from .deploy import Refusal, digest

INPUTS, RECORD = 'build-inputs.json', 'build.json'


def _read(path):
    return json.loads(path.read_bytes())


def _publish(path, record):
    """A reader sees the whole record or none."""
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    os.replace(part, path)


def build_inputs(bundle, design, jtag):
    """Name all that decides the lowering and the images. The saved inputs and outputs of the fixture do not."""
    import atlas_mlir_native
    import merlin
    from merlin.common.cache import tree_digest
    from merlin.runtime.artifact import llvm_tool
    from .toolchain import bin_dir, data_root

    manifest = _read(bundle / 'bundle.json')
    programs = []
    for program in manifest.pop('programs'):
        values = {name for name in program['files'] if name in ('inputs.safetensors', 'outputs.safetensors')}
        programs.append(dict(program, files={name: digest(bundle / program['dir'] / name)
                                             for name in sorted(program['files']) if name not in values}))
    tools = [data_root() / 'merlin-oot.json', bin_dir() / 'atlas-opt', bin_dir() / 'atlas-emit',
             *(llvm_tool(name) for name in ('mlir-opt', 'mlir-translate', 'opt', 'llc', 'clang'))]
    root, package = data_root(), Path(merlin.__file__).parent
    sources = [Path(__file__).parent, Path(atlas_mlir_native.__file__).parent, package,
               # In a checkout Merlin's package has links to folders, and the digest of a folder does not follow them.
               *(path.resolve() for path in sorted(package.rglob('*')) if path.is_symlink() and path.is_dir()),
               *(root / name for name in ('adapter', 'tools', 'runtime', 'global-opt', 'dialect'))]
    ignore = shutil.ignore_patterns('__pycache__')
    return dict(bundle=manifest, recipe=digest(bundle / 'recipe.json'), programs=programs, design=design.sha256,
                onchip=jtag, python=sys.version,
                tools={str(path): digest(path.resolve()) for path in tools},
                sources={str(path): tree_digest(path, ignore=ignore) for path in sources})


def announce(out, inputs):
    _publish(out / INPUTS, inputs)


def publish(folder):
    """List the finished files of FOLDER, so that a later fixture can take them."""
    _publish(folder / RECORD, {path.relative_to(folder).as_posix(): digest(path)
                               for path in sorted(folder.rglob('*')) if path.is_file()})


def _wait(first, path):
    """Wait for a record of the first fixture. False when that fixture has ended without it."""
    parent = parent_process()
    while not path.is_file():
        if (first / 'deploy-status.json').is_file() or parent is not None and not parent.is_alive():
            return path.is_file()
        time.sleep(1)
    return True


def same_inputs(first, inputs):
    # The record went through JSON, which has no tuples.
    return _wait(first, first / INPUTS) and _read(first / INPUTS) == json.loads(json.dumps(inputs))


def take(first, out, name):
    """Copy folder NAME of the first fixture's build and return the digest of its list, or None if it was not finished."""
    source, target = first / name, out / name
    if not _wait(first, source / RECORD):
        return None
    shutil.copyfile(source / RECORD, out / f'shared-{name}.json')
    files = _read(out / f'shared-{name}.json')
    for relative, expected in files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(source / relative, path)
        except OSError as error:
            raise Refusal(f'the build of the first fixture lost {name}/{relative}: {error}') from error
        if digest(path) != expected:
            raise Refusal(f'the build of the first fixture changed after it was published: {name}/{relative}')
    return digest(out / f'shared-{name}.json')


def load_values(bundle, lowered):
    """Load the arguments, outputs, and layouts of a capture, each stored tensor in the order that its program reads."""
    from merlin.compiler.normalize import WeightLayout, bind_layouts
    from merlin.verification.numerical import load_program

    saved = load_program(bundle, 'forward', io_only=True)
    layouts = _read(lowered / 'forward/lowering.json')['normalized']['weight_layouts']
    return bind_layouts(list(map(WeightLayout.from_record, layouts)), saved.arguments), saved.goldens, layouts


def check_values(bundle, lowered, design):
    """Run a lowered program that was taken on this fixture's own inputs, against its own saved outputs."""
    from merlin.verification.reference import evaluate, parse
    from merlin.verification.tile import evaluator, exact_words

    arguments, goldens, _ = load_values(bundle, lowered)
    results = evaluate(parse((lowered / 'forward/interface.mlir').read_text()), arguments,
                       evaluate_bound=evaluator([design]), share_runs=True)
    if len(results) != len(goldens) or not all(map(exact_words, results, goldens)):
        raise Refusal('the lowered program of the first fixture gives other values on this fixture')
