"""Fit the decision-cost model: plan = a + b M, per_cand = c + d M, choose = e + f M (seconds).
Runs one process with one BLAS thread (set before NumPy is imported, then verified)."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import json, time, platform
import numpy as np
from dataclasses import replace
try:
    from threadpoolctl import threadpool_info
    threads = [d.get('num_threads') for d in threadpool_info()]
except Exception:
    threads = 'threadpoolctl unavailable; env vars set to 1 before import'
import qaca_sim as q

base = q.Config(P=1.0, tel_delay=(0.1, 0.3), beta=10.0, kappa=1.0, eta=0.4, warmup=2, measure=6, delay_model='fixed')
MEAS = ['RR', 'MCT-cache', 'Risk-cache', 'Prediction-EWM', 'Age-triggered', 'Gap-query', 'QACA', 'QACA-Ud', 'QACA-no-uncertainty', 'Oracle-state']
ALIAS = {'Prediction-Kalman': 'Prediction-EWM', 'Prediction-only': 'Prediction-EWM', 'Random-query': 'Age-triggered',
         'Always-refresh': 'Age-triggered', 'QACA-full': 'QACA', 'QACA-topB': 'QACA', 'QACA-wait-only': 'QACA',
         'QACA-instant': 'QACA', 'QACA+EWM': 'QACA', 'QACA+Kalman': 'QACA'}
# time bookkeeping calls (accept with replay, dispatch) that the fixed 100 us overhead stands in for
acc_t, dis_t = [], []
_acc, _dis = q.World.accept, q.World.dispatch
def acc(self, *a):
    t0 = time.perf_counter_ns(); r = _acc(self, *a); acc_t.append(time.perf_counter_ns() - t0); return r
def dis(self, *a):
    t0 = time.perf_counter_ns(); r = _dis(self, *a); dis_t.append(time.perf_counter_ns() - t0); return r
q.World.accept = acc; q.World.dispatch = dis
data = {p: [] for p in MEAS}; reps = {p: {} for p in MEAS}
for M in [10, 25, 50]:
    ne = int(M * 0.8); cfg = replace(base, n_edge=ne, n_cloud=M - ne)
    libs = q.calibrate(cfg, [101])
    for seed in [901, 902, 903]:
        for p in MEAS:
            r = q.run(cfg, seed, p, libs, log_tasks=True)
            rec = r['tasks']
            data[p].append(np.stack([np.full(len(rec), M), rec[:, 19], rec[:, 17] / 1e9, rec[:, 18] / 1e9], 1))
            reps[p].setdefault(M, []).append(float((rec[:, 17] + rec[:, 18]).mean() / 1e9))
out = {'_alias': ALIAS, '_hardware': dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(),
       numpy=np.__version__, blas_threads=threads, timer='time.perf_counter_ns around plan and choose',
       M_grid=[10, 25, 50], seeds=[901, 902, 903]),
       '_bookkeeping_us': dict(accept_mean=float(np.mean(acc_t) / 1e3), accept_p99=float(np.percentile(acc_t, 99) / 1e3),
                               dispatch_mean=float(np.mean(dis_t) / 1e3), dispatch_p99=float(np.percentile(dis_t, 99) / 1e3))}
for p in MEAS:
    d = np.concatenate(data[p]); Mv, n, plan, ch = d.T
    if n.max() > 0:
        X = np.stack([np.ones_like(Mv), Mv, n, n * Mv], 1)
    else:
        X = np.stack([np.ones_like(Mv), Mv], 1)
    co, *_ = np.linalg.lstsq(X, plan, rcond=None)
    res_plan = plan - X @ co
    cc, *_ = np.linalg.lstsq(np.stack([np.ones_like(Mv), Mv], 1), ch, rcond=None)
    res_ch = ch - np.stack([np.ones_like(Mv), Mv], 1) @ cc
    pc = [float(co[2]), float(co[3])] if len(co) > 2 else [0.0, 0.0]
    rep_cv = {int(M): float(np.std(v) / np.mean(v)) for M, v in reps[p].items()}
    out[p] = dict(plan=[float(co[0]), float(co[1])], per_cand=pc, choose=[float(cc[0]), float(cc[1])],
                  resid_sd_us=dict(plan=float(res_plan.std() * 1e6), choose=float(res_ch.std() * 1e6)),
                  mean_total_us={int(M): float(np.mean(v) * 1e6) for M, v in reps[p].items()}, repeat_cv=rep_cv)
    print(p, {k: [round(x * 1e6, 2) for x in v] for k, v in out[p].items() if k in ('plan', 'per_cand', 'choose')}, out[p]['mean_total_us'])
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/cost_model.json', 'w'), indent=1)
print(out['_hardware'], out['_bookkeeping_us'])
