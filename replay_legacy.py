"""Replay check of the reused simulator-v3.0 baseline rows (release 3.1.2).

For every stratum (stage CSV, scenario, policy, tag) of the whitelisted legacy rows (results/legacy_rows_v30.json),
the archived job with the lowest seed is rebuilt from the stage definitions (test3.py, validate3.py) and rerun with
the current simulator, and every scalar outcome is compared exactly with the archived row. Measured CPU timings are
excluded: they are wall-clock measurements and do not enter simulated time. Nothing is written to the stage CSVs or
to results/raw. Writes results/replay_legacy.json.

Usage: python replay_legacy.py [--list]
"""
import os, sys, json, runpy, time
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
from multiprocessing import Pool
import numpy as np, pandas as pd
import experiments as ex
from an_common import _read_text, _ver

SKIP = {'cpu_mean_ms', 'cpu_median_ms', 'cpu_p99_ms', 'wall_s', 'sim_version', 'cfg_digest'}   # timings; provenance columns
STAGES = [('test3.py', [s]) for s in ('main', 'sweep', 'design', 'robust', 'ks', 'scale')] + \
         [('validate3.py', [n]) for n in ('primary', 'stale')]


def capture():
    """Collect the job definitions of every stage without running anything."""
    jobs = {}
    real = ex.run_jobs

    def stub(js, fname, label=None):
        for j in js:
            jobs[ex._key(j[0], j[1], j[2], j[3], j[4])] = (fname, j)
        p = f'{ex.OUT}/{fname}.csv'
        return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    ex.run_jobs = stub
    argv = sys.argv
    try:
        for script, args in STAGES:
            sys.argv = [script] + args
            runpy.run_path(script, run_name='__main__')
    finally:
        ex.run_jobs, sys.argv = real, argv
    return jobs


def group(items):
    """Run all strata of one scenario in one worker: calibrate its residual library once, then free it."""
    scen, cfg = items[0][1][0], items[0][1][1]
    ex.lib_for(scen, cfg)
    out = [one(it) for it in items]
    ex.LIBS.pop(scen, None)
    return out


def one(item):
    fname, job, ref = item
    scen, cfg, pol, seed, tag, _ = job
    t0 = time.time()
    row = ex._job((scen, cfg, pol, seed, tag, False))   # no raw log is written
    bad, n = [], 0
    for k, v in ref.items():
        if k in SKIP or k not in row:
            continue
        n += 1
        x, y = v, row[k]
        try:
            fx, fy = float(x), float(y)
            same = fx == fy or (fx != fx and fy != fy) or abs(fx - fy) <= 1e-9 * max(1.0, abs(fx))
        except (TypeError, ValueError):
            same = str(x) == str(y)
        if not same:
            bad.append([k, x, y])
    return dict(csv=fname, scenario=scen, policy=pol, tag=tag, seed=int(seed), metrics=n, mismatches=bad,
                seconds=round(time.time() - t0, 1))


if __name__ == '__main__':
    legacy = json.loads(_read_text(f'{ex.OUT}/legacy_rows_v30.json'))['rows']
    jobs = capture()
    items, strata = [], {}
    for csv, keys in legacy.items():
        d = pd.read_csv(f'{ex.OUT}/{csv}')
        idx = {ex._norm(r): i for i, r in enumerate(d[ex.KEYS].itertuples(index=False))}
        for k in keys:
            k = ex._norm(tuple(k))
            if k not in jobs:
                sys.exit(f'ERROR: legacy row {k} of {csv} is not defined by any stage')
            fname, j = jobs[k]
            s = (csv, j[0], j[2], j[4])
            if s not in strata or j[3] < strata[s][1][3]:
                strata[s] = (fname, j, d.iloc[idx[k]].to_dict())
    items = sorted(strata.values(), key=lambda t: (t[0], t[1][0], t[1][2]))
    print(f'{sum(len(v) for v in legacy.values())} legacy rows in {len(items)} strata', flush=True)
    if '--list' in sys.argv:
        for f, j, _ in items:
            print(f, j[0], j[2], j[4], j[3])
        sys.exit(0)
    groups = {}
    for it in items:
        groups.setdefault(it[1][0], []).append(it)
    order = sorted(groups.values(), key=lambda g: -g[0][1][1].n_edge - g[0][1][1].n_cloud)   # largest systems first
    res = []
    with Pool(2, maxtasksperchild=1) as p:
        for rs in p.imap_unordered(group, order, chunksize=1):
          for r in rs:
            res.append(r)
            print(f"{r['csv']:16s} {r['scenario']:24s} {r['policy']:18s} seed {r['seed']}  {len(r['mismatches'])} mismatches"
                  f"  ({r['seconds']} s)", flush=True)
    rep = dict(note=__doc__.strip().split('\n')[0], legacy_rows=sum(len(v) for v in legacy.values()), strata=len(res),
               metrics_compared=sum(r['metrics'] for r in res),
               strata_with_mismatch=sum(bool(r['mismatches']) for r in res),
               runs=sorted(res, key=lambda r: (r['csv'], r['scenario'], r['policy'])))
    with open(f'{ex.OUT}/replay_legacy.json', 'w') as f:
        json.dump(rep, f, indent=1, default=str)
    print({k: v for k, v in rep.items() if k != 'runs'})
