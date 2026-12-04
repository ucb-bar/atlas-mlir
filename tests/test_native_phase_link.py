"""Validate the permitted scalar library calls in native host phases."""

import pytest

from merlin.runtime.phase_object import phase_library_calls


REFERENCE = """
      2e4:       auipc  ra, 0x0
                 00000000000002e4:  R_RISCV_CALL_PLT expf
      2e8:       jalr   ra <.Lpcrel_hi9+0x62>
      2ec:       fsw    fa0, 0x0(s10)
      2f0:       ret
"""


def test_native_phase_direct_libm_call():
    assert phase_library_calls(REFERENCE, admitted=("expf",)) == {"expf"}
    assert phase_library_calls("2e0: ret\n", admitted=("expf",)) == set()


def test_native_phase_call_offsets_are_section_local():
    code = ("Disassembly of section .text.first:\n" + REFERENCE
            + "Disassembly of section .text.second:\n" + REFERENCE.replace("expf", "erff"))
    assert phase_library_calls(code, admitted=("expf", "erff")) == {"expf", "erff"}
    with pytest.raises(ValueError, match="unverified call"):
        phase_library_calls(code, admitted=("erff",))


@pytest.mark.parametrize("code", [
    REFERENCE.replace("expf", "dlsym"),
    REFERENCE.replace("expf", "expf + 0x4"),
    REFERENCE.replace("jalr   ra", "jalr   a0"),
    REFERENCE.replace("R_RISCV_CALL_PLT expf", "R_RISCV_RELAX *ABS*"),
    REFERENCE + "2f4: jr a0\n",
])
def test_native_phase_rejects_unverified_call(code):
    with pytest.raises(ValueError, match="unverified call"):
        phase_library_calls(code, admitted=("expf",))


def test_authored_host_math_refuses_mismatched_probe(tmp_path, monkeypatch):
    from atlas_mlir.deploy import Refusal
    from atlas_mlir.deployment_stages import authored_host_math
    from merlin.runtime import host_math_supplier
    from merlin.runtime.host_math_supplier import qualification

    handoff = tmp_path / 'handoff'
    handoff.mkdir()
    (handoff / 'abi.json').write_text(
        '{"host_phases": [{"entry": "phase", "rv64": "phase.rv64.o", "native": "phase.native.o"}]}'
    )
    objects = [handoff / f'phase.{target}.o' for target in ('rv64', 'native')]
    for obj in objects:
        obj.write_bytes(b'object')

    def fail_probe(paths, out, log, *, policy_sha256, vectors_sha256):
        assert paths == objects
        assert policy_sha256 == host_math_supplier.sha256(host_math_supplier.POLICY_PATH)
        assert vectors_sha256 == host_math_supplier.sha256(qualification.VECTORS_PATH)
        raise ValueError('rv64 host-math archive self-test failed')

    monkeypatch.setattr(qualification, 'qualify_supplier', fail_probe)
    with pytest.raises(Refusal, match='rv64 host-math archive self-test failed'):
        authored_host_math(tmp_path, tmp_path)


def test_rv64_objects_refuse_archive_changed_during_preparation(tmp_path, monkeypatch):
    from atlas_mlir import deployment_link
    from atlas_mlir.deploy import Refusal, digest

    monkeypatch.setenv('ATLAS_BAREMETAL_IDE', str(tmp_path))
    monkeypatch.setattr(deployment_link.shutil, 'which', lambda name: name)
    monkeypatch.setattr(deployment_link, 'window_zero_spans', lambda *_: [])
    monkeypatch.setattr(deployment_link, '_configure_check', lambda _: None)
    for member, text in (
        ('glossy/src/startup/crt0.S', '_start:\n.cfi_startproc\nli t0, (MSTATUS_FS | MSTATUS_XS | MSTATUS_VS)\ncsrs mstatus, t0\n'),
        ('glossy/src/trap/trap.S', 'li t0, MSTATUS_MPP\ncsrs mstatus, t0\n'),
        ('handoff/abi.json', '{"source":"main.c","header":"main.h"}'),
        ('handoff/main.c', ''),
        ('handoff/main.h', ''),
        ('handoff/deployment_adapter.h', ''),
        ('application-c.json', '{}'),
    ):
        path = tmp_path / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    archive = tmp_path / 'libmerlin-host-math.a'
    archive.write_bytes(b'qualified archive')
    context = dict(
        out=tmp_path, application=tmp_path, transport='spi',
        settings=dict(clock_hz=100_000_000, mtime_hz=100_000, receiver_baud=115_200),
        authored_host_math=dict(functions=['expf'], archives={'rv64': dict(path=archive, sha256=digest(archive))}),
        binding=dict(platform_deployment={'calls': [{'placement': 'device'}]},
                     generated={f'handoff/{name}': b'' for name in
                                ('chip.ld', 'window.S', 'window.bin', 'harness_sha256.h')}),
    )

    def run(command, log, *, env):
        if 'atlas_deployment_sizing' in command:
            archive.write_bytes(b'drifted archive')

    monkeypatch.setattr(deployment_link, '_run', run)
    with pytest.raises(Refusal, match='hash drift: .*libmerlin-host-math.a'):
        deployment_link.objects(context)
    assert 'objects' not in context
