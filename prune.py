"""Move rows that no current stage manifest lists (results of superseded configurations) out of the stage CSVs."""
import json, glob, os, pandas as pd
from experiments import KEYS, _norm, OUT
want = {}
for m in glob.glob(f'{OUT}/manifest/*.json'):
    man = json.load(open(m))
    want.setdefault(man['csv'], set()).update(_norm(tuple(k)) for k in man['keys'])
os.makedirs(f'{OUT}/v30_superseded', exist_ok=True)
for csv, keys in sorted(want.items()):
    d = pd.read_csv(f'{OUT}/{csv}')
    k = [_norm(r) for r in d[KEYS].itertuples(index=False)]
    keep = [x in keys for x in k]
    if not all(keep):
        d[[not x for x in keep]].to_csv(f'{OUT}/v30_superseded/orphans_{csv}', index=False)
        d[keep].to_csv(f'{OUT}/{csv}.tmp', index=False); os.replace(f'{OUT}/{csv}.tmp', f'{OUT}/{csv}')
    print(csv, 'kept', sum(keep), 'moved', len(keep) - sum(keep))
