"""One-off: freeze the whitelist of reused simulator-v3.0 baseline rows that carry no configuration digest.
Run once, at release 3.1.2; afterwards the preflight rejects any other row without a digest.
Refuses to list QACA-family rows or rows from another simulator version."""
import json, sys, pandas as pd
from an_common import R, manifests, _ver
from experiments import KEYS, _norm

out, n = {}, 0
for csv in sorted({m['csv'] for m in manifests()}):
    want = {_norm(tuple(k)) for m in manifests() if m['csv'] == csv for k in m['keys']}
    d = pd.read_csv(f'{R}/{csv}')
    g = d.cfg_digest if 'cfg_digest' in d else pd.Series([None] * len(d))
    rows = []
    for r, dg, p, v in zip(d[KEYS].itertuples(index=False), g, d.policy, [_ver(x) for x in d.sim_version]):
        k = _norm(r)
        if k in want and not isinstance(dg, str):
            if p.startswith('QACA') or v not in ('nan', ''):
                sys.exit(f'refusing: {csv} row {k} ({p}, v{v}) has no digest and is not a v3.0 baseline row')
            rows.append(list(k))
    if rows:
        out[csv] = rows; n += len(rows)
json.dump(dict(note='Reused simulator-v3.0 baseline rows without configuration digests; covered by xversion_check.json',
               count=n, rows=out), open(f'{R}/legacy_rows_v30.json', 'w'), default=str)
print('legacy rows', n, {k: len(v) for k, v in out.items()})
