#!/usr/bin/env python3
"""Isolate the first host RMSNorm in a prepared 32-token TinyLlama session.

This diagnostic links the published native object without recompiling it. It
does not alter the checkpoint oracle, the deployment, or any qualification gate.
Run with the same ATEN_CPU_CAPABILITY and Torch environment as the oracle.
"""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from safetensors import safe_open
import torch
import transformers
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from atlas_mlir.deploy import check_hashes, digest


def words(value):
    return value.detach().view(torch.uint16).numpy()


def mismatch(left, right):
    different = words(left) != words(right)
    return dict(elements=int(different.sum()),
                per_token=different.reshape(32, 2048).sum(axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('publication', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    publication, out = args.publication.resolve(), args.out.resolve()
    prepared = json.loads((publication / 'prepared.json').read_text())
    check_hashes(prepared['sources'])
    check_hashes(prepared['artifacts'])
    application = publication / 'application'
    manifest = json.loads((application / 'manifest.json').read_text())
    hashes = {str(application / name): value for name, value in manifest['stage_artifacts'].items()}
    check_hashes(hashes)

    # Refuse a different ABI before calling a bare-pointer native function.
    buffered = publication / 'host-0/host.buffers.mlir'
    signature = re.search(r'function_type = \(([^\n]+?)\) -> \(\)', buffered.read_text())
    if signature is None:
        raise ValueError('first host region has no recognized bufferized ABI')
    types = signature[1].split(', ')
    expected = ['memref<1x32xi64>', 'memref<32000x2048xbf16>', 'memref<2048xbf16>',
                'memref<1x32x2048xbf16>', 'memref<1x32x2048xbf16>']
    temporary = re.fullmatch(r'memref<(\d+)xi8>', types[-1])
    if types[:-1] != expected or temporary is None:
        raise ValueError('diagnostic requires the original embedding/RMSNorm host ABI')
    out.mkdir(parents=True, exist_ok=False)
    obj = application / 'handoff/atlas_phase_0.native.o'
    library_path = out / 'first-host-region.so'
    command = ['gcc', '-shared', str(obj), '-lm', '-o', str(library_path)]
    subprocess.run(command, check=True, capture_output=True)

    checkpoint = Path(prepared['checkpoint']['checkpoint']) / 'model.safetensors'
    checkpoint_hash = digest(checkpoint)
    with safe_open(checkpoint, framework='pt', device='cpu') as weights:
        embedding = weights.get_tensor('model.embed_tokens.weight')
        norm_weight = weights.get_tensor('model.layers.0.input_layernorm.weight')
    deployment = json.loads((application / 'deployment.json').read_text())
    inputs_by_id = {row['id']: row['index'] for row in deployment['inputs']}
    with np.load(publication / 'inputs.npz', allow_pickle=False) as inputs:
        tokens = torch.from_numpy(inputs[f'input_{inputs_by_id["arg355"]}'].copy())
    driver = (application / 'handoff/capsule_combined.c').read_text()
    arguments = re.search(r'const void \*inputs\[\] = \{([^}]+)\}', driver)
    call = re.search(r'\n  atlas_phase_0\(([^;\n]+)\);', driver)
    if arguments is None or call is None:
        raise ValueError('cannot identify first host call and its input addresses')
    addresses = [int(x) for x in re.findall(r'UINT64_C\((\d+)\)', arguments[1])]
    indices = [int(x) for x in re.findall(r'inputs\[(\d+)\]', call[1])]
    if len(indices) != 3 or indices[0] != inputs_by_id['arg355']:
        raise ValueError('first host call has an unexpected input mapping')
    parameters = deployment['parameters']
    with (application / parameters['path']).open('rb') as stream:
        for index, value in zip(indices[1:], (embedding, norm_weight), strict=True):
            raw = words(value).tobytes()
            offset = addresses[index] - parameters['address']
            if not 0 <= offset < offset + len(raw) <= parameters['bytes']:
                raise ValueError('first host parameter lies outside the published inventory')
            stream.seek(offset)
            if stream.read(len(raw)) != raw:
                raise ValueError('checkpoint embedding/norm weight differs from published parameter')
    if (tokens.shape != (1, 32) or tokens.dtype != torch.int64
            or tokens.tolist() != prepared['checkpoint']['input_ids']['prefill']
            or embedding.shape != (32000, 2048) or norm_weight.shape != (2048,)
            or embedding.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16
            or int(tokens.min()) < 0 or int(tokens.max()) >= 32000):
        raise ValueError('checkpoint or input shapes differ from the prepared session')
    source_embedding = embedding[tokens].contiguous()
    native_embedding, native_norm = torch.empty_like(source_embedding), torch.empty_like(source_embedding)
    scratch = torch.empty(int(temporary[1]), dtype=torch.uint8)
    library = ct.CDLL(str(library_path))
    function = library.atlas_phase_0
    function.argtypes, function.restype = [ct.c_void_p] * 6, None
    function(*(t.data_ptr() for t in
               (tokens, embedding, norm_weight, native_embedding, native_norm, scratch)))
    norm = LlamaRMSNorm(2048, eps=1e-5).eval()
    norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
    with torch.no_grad():
        source_norm = norm(source_embedding)
        values = source_embedding.float()
        squared = values * values
        sequential_sum = torch.zeros_like(squared[..., :1])
        for i in range(2048):
            sequential_sum += squared[..., i:i + 1]
        sequential_mean = sequential_sum / 2048
        torch_mean = squared.mean(dim=-1, keepdim=True)
        sequential_norm = (values * torch.rsqrt(sequential_mean + 1e-5)).bfloat16() * norm_weight
    np.savez(out / 'cutpoint.npz', tokens=tokens.numpy(), native_embedding=words(native_embedding),
             source_embedding=words(source_embedding), native_norm=words(native_norm),
             source_norm=words(source_norm), sequential_norm=words(sequential_norm),
             torch_mean=torch_mean.numpy(), sequential_mean=sequential_mean.numpy())
    report = dict(schema='atlas.tinyllama-host-norm-diagnostic.v1',
                  scope='First host region only, before any NPU launch; not checkpoint qualification',
                  embedding_vs_source=mismatch(native_embedding, source_embedding),
                  norm_vs_source=mismatch(native_norm, source_norm),
                  norm_vs_sequential=mismatch(native_norm, sequential_norm),
                  max_absolute_mean_difference=float((torch_mean - sequential_mean).abs().max()),
                  cpu_capability=os.environ.get('ATEN_CPU_CAPABILITY'), torch_version=torch.__version__,
                  transformers_version=transformers.__version__, threads=torch.get_num_threads(),
                  evidence={str(p): digest(p) for p in
                            (Path(__file__), publication / 'prepared.json', buffered, obj,
                             library_path, out / 'cutpoint.npz')},
                  checkpoint=dict(path=str(checkpoint), sha256=checkpoint_hash), link_command=command)
    check_hashes(prepared['sources'])
    check_hashes(prepared['artifacts'])
    check_hashes(hashes)
    (out / 'diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in
                      ('embedding_vs_source', 'norm_vs_source', 'norm_vs_sequential')}, indent=2))


if __name__ == '__main__':
    main()
