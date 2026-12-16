"""Release 3.1.3: decision-cost ratios for the K values added by the second confirmation (Risk-cache K = 4096, 8192;
QACA K = 128), measured in one session against a K = 32 reference measured in the same session, exactly as
measure_k.py does. Only missing keys are added to results/cost_model.json; existing ratios are left unchanged."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json
from dataclasses import replace
import measure_k_core as mk

NEW = [('Risk-cache', [4096, 8192]), ('QACA', [128])]
cm = json.load(open('results/cost_model.json'))
raw = cm.setdefault('_raw_us_k2', {})
for pol, Ks in NEW:
    ref, cv = mk.mean_cost(replace(mk.base, K=32, K_post=32), pol)
    raw[f'{pol}@K32_ref'] = [ref * 1e6, cv]
    for K in Ks:
        if str(K) in cm['_K_ratio'][pol]:
            continue
        m, cv = mk.mean_cost(replace(mk.base, K=K, K_post=K), pol)
        cm['_K_ratio'][pol][str(K)] = m / ref
        raw[f'{pol}@K{K}'] = [m * 1e6, cv]
        print(pol, 'K', K, f'{m*1e6:.0f} us (cv {cv:.2f}) ratio {m/ref:.2f}', flush=True)
json.dump(cm, open('results/cost_model.json.tmp', 'w'), indent=1); os.replace('results/cost_model.json.tmp', 'results/cost_model.json')
