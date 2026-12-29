import json
import runpy
from pathlib import Path

import pytest

from atlas_mlir_native import soc


@pytest.mark.parametrize(
    'table,edit,reason',
    [
        ('resources', lambda rows: rows.append(rows[0]), 'unique identities'),
        ('clocks', lambda rows: rows.append(rows[0]), 'unique identities'),
        ('memory_regions', lambda rows: rows.append(rows[0]), 'unique identities'),
        ('resources', lambda rows: rows[0].update(clock_domain='missing'), 'undeclared clock domain'),
        ('memory_regions', lambda rows: rows[0].update(owner='missing'), 'undeclared owner'),
        ('memory_regions', lambda rows: rows.append(dict(rows[0], id='overlap')), 'regions overlap'),
    ],
)
def test_invalid_soc_declaration_is_refused(tmp_path, table, edit, reason):
    document = json.loads(soc.DECLARATION.read_bytes())
    edit(document[table])
    source = tmp_path / 'soc.py'
    source.write_bytes(Path(soc.__file__).read_bytes())
    source.with_name(soc.DECLARATION.name).write_text(json.dumps(document))
    with pytest.raises(ValueError, match=reason):
        runpy.run_path(str(source))


@pytest.mark.parametrize('method,kind', [('memory_region', 'memory region'), ('resource', 'resource')])
def test_soc_lookup_refuses_unknown_id(method, kind):
    with pytest.raises(ValueError, match=f"SoC declares no {kind} 'missing'"):
        getattr(soc.SOC, method)('missing')
