"""One-time migration of the v3.0 results to simulator v3.1 (run once, before driver3.sh).

v3.1 changes only QACA's lookahead (post-query estimator and epochs) and makes the decision cost depend on K and S.
Baseline code paths are unchanged (bit-identical outputs, checked on stale seed 1001 for all baselines), so baseline rows
are kept. This script snapshots every CSV to results/v30_superseded/, then removes the rows that v3.1 must regenerate:
all QACA-family rows, and every row with K != 32 or S != 8 (their decision cost changed). The v5 confirmation
(seeds 3001-3030, simulator v3.0) is moved to the snapshot as a whole; v3.1 uses new confirmation seeds."""
import os, shutil, glob, json, time
import pandas as pd
R = 'results'; SUP = f'{R}/v30_superseded'
if os.path.exists(SUP):
    raise SystemExit('migration already done (results/v30_superseded exists)')
os.makedirs(SUP)
shutil.rmtree('marks', ignore_errors=True)               # stage marks of the v3.0 chain must not survive
log = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'removed': {}}
for f in [f'{R}/confirm.csv', f'{R}/confirm_plan.json', f'{R}/audit_candidates.csv.gz']:
    if os.path.exists(f):
        shutil.move(f, SUP)
for f in sorted(glob.glob(f'{R}/*.csv')):
    shutil.copy2(f, SUP)
for f in sorted(glob.glob(f'{R}/*.csv')):
    d = pd.read_csv(f)
    drop = d.policy.str.startswith('QACA') | (d.K != 32) | (d.S != 8)
    log['removed'][os.path.basename(f)] = int(drop.sum())
    d[~drop].to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)
os.makedirs('/home/claude/v30_raw_superseded', exist_ok=True)          # outside the archive: these are in the v3.0 archive (edit the path)
for f in sorted(set(glob.glob(f'{R}/raw/confirm_*.npz')) | set(glob.glob(f'{R}/raw/*_QACA*.npz'))):
    shutil.move(f, '/home/claude/v30_raw_superseded/')
json.dump(log, open(f'{SUP}/migration_log.json', 'w'), indent=1); print(json.dumps(log, indent=1))
