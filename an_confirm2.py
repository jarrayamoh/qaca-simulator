"""Analysis of the second confirmation (release 3.1.3), exactly as declared in results/confirm_plan_v2.json.

Co-primary: DMR (pp) and P99 response time (ms), QACA minus the tuned high-K Risk-cache, at P = 1 s and 2 s.
Holm over the four Wilcoxon signed-rank p-values (two-sided, zero differences removed). Estimates: mean paired
difference with a 95% percentile bootstrap interval (100,000 resamples, per comparison, not simultaneous) and the
Hodges-Lehmann estimate (median of Walsh averages), which is the location the Wilcoxon test targets.
Secondary, descriptive and unadjusted: P95 and mean response time, bytes, dispatcher utilization, query rate, and the
K = 32 Risk-cache reference. Writes results/summaries/confirm2*.csv and confirm2.json.
"""
import json, hashlib, sys
import numpy as np, pandas as pd
from an_common import R, load_stage, paired_diff, boot, holm, B_CONF, _read_text
from scipy.stats import wilcoxon

S = f'{R}/summaries'
txt = _read_text(f'{R}/confirm_plan_v2.json')
if _read_text(f'{R}/confirm_plan_v2.json.sha256').split()[0] != hashlib.sha256(txt.encode()).hexdigest():
    sys.exit('ERROR: plan hash mismatch')
plan = json.loads(txt)
d = load_stage('confirm2.csv')
assert sorted(d.seed.unique()) == plan['seeds'], 'confirmation seeds differ from the plan'


def hl(x):
    x = np.asarray(x, float); i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2.0))


rows, ps = [], []
for P in [1.0, 2.0]:
    x = d[(d.P == P) & (d.tag == 'confirm2')]
    for ep, col, sc in [('DMR', 'DMR', 100.0), ('P99', 'p99_rt', 1.0)]:
        v = paired_diff(x, 'QACA', 'Risk-cache', col, sc)
        m, lo, hi = boot(v.values, f'confirm2|{P:g}|{ep}', B_CONF)
        nz = v.values[v.values != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
        rows.append(dict(P=P, endpoint=ep, n=len(v), mean=m, lo=lo, hi=hi, hl=hl(v.values), p=p,
                         qaca=float(x[x.policy == 'QACA'][col].mean() * sc),
                         base=float(x[x.policy == 'Risk-cache'][col].mean() * sc)))
        ps.append(p)
for r_, a in zip(rows, holm(ps)):
    r_['p_holm'] = float(a)
prim = pd.DataFrame(rows)
prim.to_csv(f'{S}/confirm2_primary.csv', index=False)

sec = []
for P in [1.0, 2.0]:
    x = d[d.P == P]
    for pol, tag in [('QACA', 'confirm2'), ('Risk-cache', 'confirm2'), ('Risk-cache', 'confirm2_ref')]:
        y = x[(x.policy == pol) & (x.tag == tag)]
        sec.append(dict(P=P, config=f"{pol} K = {int(y.K.iloc[0])}" + (f", eta = {y.eta.iloc[0]:g}" if pol == 'QACA' else ''),
                        reference=tag == 'confirm2_ref', n=len(y), DMR=y.DMR.mean() * 100, p95=y.p95_rt.mean(),
                        p99=y.p99_rt.mean(), mean_rt=y.mean_rt.mean(), bytes=y.bytes_per_task.mean(),
                        sched=y.sched_util.mean() * 100, query_rate=y.query_rate.mean() * 100))
pd.DataFrame(sec).to_csv(f'{S}/confirm2_secondary.csv', index=False)

pr = plan['practical']; prac = {}
for P in [1.0, 2.0]:
    s_ = {r_['endpoint']: r_ for r_ in rows if r_['P'] == P}
    q_ = [r_ for r_ in sec if r_['P'] == P and r_['config'].startswith('QACA')][0]
    b_ = [r_ for r_ in sec if r_['P'] == P and r_['config'].startswith('Risk-cache') and not r_['reference']][0]
    prac[f'{P:g}'] = dict(
        dmr=bool(-s_['DMR']['mean'] >= pr['min_dmr_reduction_pp'] and s_['DMR']['hi'] < 0),
        p99=bool(-s_['P99']['mean'] >= pr['min_p99_reduction_ms'] and s_['P99']['hi'] < 0),
        bytes=bool(q_['bytes'] - b_['bytes'] <= pr['max_extra_bytes_per_task']),
        util=bool(q_['sched'] <= 100 * pr['max_dispatcher_util']))
json.dump(dict(plan_sha256=hashlib.sha256(txt.encode()).hexdigest(), settings={k: plan[k] for k in ('1', '2')},
               n=plan['sample_size']['n'], primary=rows, practical=prac), open(f'{S}/confirm2.json', 'w'), indent=1, default=str)
print(prim.round(4).to_string()); print(pd.DataFrame(sec).round(3).to_string()); print(json.dumps(prac))
