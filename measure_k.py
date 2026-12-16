"""Scaling of the decision cost with K (prior draws) and S (hypothetical observations) at M = 10.
Ratios measured_cost(K or S) / measured_cost(K = 32, S = 8) are measured in one session and applied to the archived
M-dependent coefficients (results/cost_model.json), so the reference costs at K = 32, S = 8 stay as fitted.
Writes the ratios into cost_model.json under '_K_ratio' and '_S_ratio'."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json
import numpy as np
from dataclasses import replace
import qaca_sim as q

base = q.Config(P=1.0, tel_delay=(0.1, 0.3), beta=10.0, kappa=1.0, eta=0.4, warmup=2, measure=6, delay_model='fixed')
libs = q.calibrate(base, [101])
SEEDS = [901, 902, 903]


def mean_cost(cfg, pol):
    v = []
    for rep in range(2):
        for s in SEEDS:
            rec = q.run(cfg, s, pol, libs, log_tasks=True)['tasks']
            v.append((rec[:, 17] + rec[:, 18]).mean() / 1e9)
    return float(np.mean(v)), float(np.std(v) / np.mean(v))


out = {'_K_ratio': {}, '_S_ratio': {}, '_raw_us': {}}
for pol, Ks in [('Risk-cache', [8, 32, 64, 128, 256, 512]), ('QACA', [8, 32, 64])]:
    ref = None; out['_K_ratio'][pol] = {}
    for K in sorted(Ks, key=lambda k: k != 32):
        m, cv = mean_cost(replace(base, K=K, K_post=K), pol)
        ref = m if K == 32 else ref
        out['_K_ratio'][pol][str(K)] = m / ref
        out['_raw_us'][f'{pol}@K{K}'] = [m * 1e6, cv]
        print(pol, 'K', K, f'{m*1e6:.0f} us (cv {cv:.2f}) ratio {m/ref:.2f}', flush=True)
out['_S_ratio']['QACA'] = {}
ref = None
for S in [8, 4, 16]:
    m, cv = mean_cost(replace(base, S=S), 'QACA')
    ref = m if S == 8 else ref
    out['_S_ratio']['QACA'][str(S)] = m / ref
    out['_raw_us'][f'QACA@S{S}'] = [m * 1e6, cv]
    print('QACA S', S, f'{m*1e6:.0f} us ratio {m/ref:.2f}', flush=True)
cm = json.load(open('results/cost_model.json'))
cm.update(out)
json.dump(cm, open('results/cost_model.json.tmp', 'w'), indent=1); os.replace('results/cost_model.json.tmp', 'results/cost_model.json')
