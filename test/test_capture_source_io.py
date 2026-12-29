import json
from atlas_mlir_native.reference_eval import source_io


def test_capture_replays_the_authenticated_trace_bytes(tmp_path, monkeypatch):
    target = 'aten._upsample_bilinear2d_aa.default'
    trace = tmp_path / 'frontend-trace.json'
    trace.write_text(json.dumps({'graphs': {'quantized': {'nodes': [{'target': target}]}}}))
    artifacts = {trace.name: {'bytes': trace.stat().st_size, 'sha256': source_io.digest(trace)}}
    for name in ('weights.safetensors', 'inputs.npz'):
        (tmp_path / name).write_bytes(b'')
        artifacts[name] = {'bytes': 0, 'sha256': source_io.digest(tmp_path / name)}
    receipt = tmp_path / 'capture_receipt.json'
    receipt.write_text(json.dumps({'artifacts': artifacts, 'environment': {'cpu_capability': 'AVX2'}}))
    original_digest = source_io.digest

    def swap_after_hash(path):
        sha256 = original_digest(path)
        if path == trace:
            trace.write_text(trace.read_text().replace(target, 'aten.relu.default'))
        return sha256

    monkeypatch.setattr(source_io, 'digest', swap_after_hash)
    _, nodes, _ = source_io.capture_sources(tmp_path, receipt_sha256=original_digest(receipt))
    assert nodes == [{'target': target, 'source_cpu_capability': 'AVX2'}]
