"""Stratified cross-version check (simulator v3.0 vs v3.1) of the baseline code paths whose archived rows were reused.
Usage: python xversion_check.py <path to qaca_sim_v30.py>. Runs every baseline policy on two test seeds in seven
scenario types under both versions and compares every scalar outcome metric exactly (measured CPU times excluded,
they do not enter simulated time). Writes results/xversion_check.json."""
import os, sys, json, importlib.util
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
from dataclasses import replace, asdict
from multiprocessing import Pool
import numpy as np
import qaca_sim as new
from experiments import frozen, CAL_SEEDS

spec = importlib.util.spec_from_file_location('qaca_sim_v30', sys.argv[1])
old = importlib.util.module_from_spec(spec); sys.modules['qaca_sim_v30'] = old; spec.loader.exec_module(old)
POLS = ['RR', 'MCT-cache', 'Risk-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Age-triggered', 'Random-query', 'Gap-query', 'Oracle-state']
p, s = frozen('primary'), frozen('stale')
SCEN = {'primary': p, 'stale': s, 'stale_P2': replace(s, P=2.0), 'heavy_stale': replace(p, rho=0.6, P=1.0, tel_delay=(0.1, 0.3)),
        'poisson': replace(p, bursty=False), 'noisy': replace(p, noise=0.15), 'expensive_query': replace(p, rtt_scale=3.0)}
SEEDS = [1002, 1017]
SKIP = {'cpu_mean_ms', 'cpu_median_ms', 'cpu_p99_ms'}           # measured wall-clock timings; they do not enter simulated time


def one(args):
    name, ver = args
    mod = new if ver == 'v3.1' else old
    cfg = mod.Config(**asdict(SCEN[name]))
    libs = mod.calibrate(cfg, CAL_SEEDS)
    out = {}
    for pol in POLS:
        for sd in SEEDS:
            r = mod.run(cfg, sd, pol, libs)
            out[f'{pol}|{sd}'] = {k: float(v) for k, v in r.items() if np.isscalar(v) and not isinstance(v, str) and k not in SKIP}
    return name, ver, out


if __name__ == '__main__':
    with Pool(2) as pool:
        res = pool.map(one, [(n, v) for n in SCEN for v in ('v3.0', 'v3.1')], chunksize=1)
    R = {(n, v): o for n, v, o in res}
    report = {'scenarios': list(SCEN), 'seeds': SEEDS, 'policies': POLS, 'runs_compared': 0, 'metrics_compared': 0, 'mismatches': []}
    for n in SCEN:
        a, b = R[(n, 'v3.0')], R[(n, 'v3.1')]
        for k in a:
            report['runs_compared'] += 1
            for m in a[k]:
                report['metrics_compared'] += 1
                x, y = a[k][m], b[k][m]
                if not (x == y or (x != x and y != y)):
                    report['mismatches'].append([n, k, m, x, y])
    json.dump(report, open('results/xversion_check.json', 'w'), indent=1)
    print({k: v for k, v in report.items() if k != 'mismatches'}, 'mismatches:', len(report['mismatches']))
