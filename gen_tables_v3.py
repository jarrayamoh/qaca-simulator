"""Render the manuscript tables (markdown) from results/summaries; writes results/summaries/md_tables.json."""
import pandas as pd, numpy as np, json, os, glob, sys

def _read_text(p):
    with open(p) as f_:
        return f_.read()


S = 'results/summaries'; md = {}


def fmt_p(p):
    """p-value for tables: four decimals, or '< 0.0001'."""
    return '< 0.0001' if p < 0.0001 else f'{p:.4f}'

# refuse stale summaries: every summary must be newer than every stage CSV, the audit file and the plan it depends on
inputs = glob.glob('results/*.csv') + glob.glob('results/audit_candidates.csv.gz') + glob.glob('results/confirm_plan_v31.json')
newest = max(os.path.getmtime(f) for f in inputs)
stale = [f for f in glob.glob(f'{S}/*.csv') + glob.glob(f'{S}/*.json') if os.path.getmtime(f) < newest and not f.endswith('md_tables.json')]
if stale:
    sys.exit(f'ERROR: {len(stale)} summaries are older than their inputs (e.g. {stale[0]}); run an3.py first')


def sep(ws):
    return '|' + '|'.join(':' + '-' * w for w in ws) + '|'


# ---- cost model
c = json.loads(_read_text('results/cost_model.json'))
rows = ['| Policy | Planning (µs) | Per lookahead candidate (µs) | Choice (µs) | Mean total at M = 10 / 25 / 50 (µs) | Fit residual SD, planning / choice (µs) |',
        sep([16, 14, 12, 14, 16, 12])]


def lin(v, k):
    a, b = v[k][0] * 1e6, v[k][1] * 1e6
    if abs(a) < 0.05 and abs(b) < 0.005:
        return '0'
    return f'{a:.1f}' if abs(b) < 0.005 else f'{a:.1f} + {b:.2f} M'


for p in ['RR', 'MCT-cache', 'Risk-cache', 'Prediction-EWM', 'Age-triggered', 'Gap-query', 'QACA', 'QACA-Ud', 'QACA-no-uncertainty', 'Oracle-state']:
    v = c[p]; mt = v['mean_total_us']; rs = v['resid_sd_us']
    rows.append(f"| {p} | {lin(v, 'plan')} | {lin(v, 'per_cand')} | {lin(v, 'choose')} | {' / '.join((f'{mt[k]:.1f}' if mt[k] < 10 else f'{mt[k]:.0f}') for k in ('10', '25', '50'))} | {rs['plan']:.1f} / {rs['choose']:.1f} |")
al = c['_alias']
rows.append('')
rows.append('Shared coefficients: ' + '; '.join(f'{k} uses {v}' for k, v in al.items() if k != 'Prediction-only') + '.')
md['COSTTABLE'] = '\n'.join(rows)

# ---- tuned settings
fp = json.loads(_read_text('results/frozen_primary.json')); fs = json.loads(_read_text('results/frozen_stale.json'))
rows = ['Table: Table 5. Settings selected on validation seeds under the measured-cost model.', '',
        '| Scenario | β | κ | η | Age threshold (s) | Random-query p | Gap threshold | Kalman q / r (s²) |', sep([10, 5, 5, 5, 8, 8, 8, 12])]
for name, f in [('Primary', fp), ('Stale', fs)]:
    rows.append(f"| {name} | {f['beta']:g} | {f['kappa']:g} | {f['eta']:g} | {f['age_threshold']:g} | {f['random_p']:g} | {f['gap_threshold']:g} | {f['kf_q']:g} / {f['kf_r']:g} |")
md['TUNEDTABLE'] = '\n'.join(rows)

# ---- main tables: outcomes and resources split
t = pd.read_csv(f'{S}/table_main.csv')
for sc in ['primary', 'stale']:
    a = ['| Policy | DMR (%) | Mean RT (ms) | P95 RT (ms) | P99 RT (ms) | Mean loss |', sep([16, 18, 8, 8, 8, 8])]
    b = ['| Policy | Bytes per measured task (window) | Query bytes of measured tasks | Queries (% of tasks) | Dispatcher util. (%) | Implied load (%) | Node computing util. (%) | Node reserved occ. (%) |',
         sep([16, 10, 10, 8, 8, 8, 8, 8])]
    for _, r in t[t.scenario == sc].iterrows():
        nm = f"**{r.policy}**" if r.policy == 'QACA' else r.policy
        dmr = r.DMR if r.DMR_m < 99.99 else '100.0'
        a.append(f"| {nm} | {dmr} | {r.mean_rt_m:,.0f} | {r.p95_rt_m:,.0f} | {r.p99_rt_m:,.0f} | {r.mean_loss_m:.3f} |")
        b.append(f"| {nm} | {r.bytes_per_task_m:.1f} | {r.cohort_query_bytes_per_task_m:.1f} | {r.query_rate_m:.2f} | {r.sched_util_m:.1f} | {r.implied_compute_util_m:.1f} | {r.compute_util_m:.1f} | {r.reserved_occ_m:.1f} |")
    md['MAIN_' + sc] = '\n'.join(a); md['RES_' + sc] = '\n'.join(b)
pm = pd.read_csv(f'{S}/paired_main.csv')
rows = ['| Scenario | Comparison | Metric | Mean difference [95% CI] | Wilcoxon p | Holm p |', sep([8, 22, 10, 20, 8, 8])]
for _, r in pm.iterrows():
    unit = {'DMR (pp)': 'pp', 'mean_rt': 'ms', 'p95_rt': 'ms', 'p99_rt': 'ms', 'bytes_per_task': 'bytes', 'mean_loss': '', 'sched_util': 'pp'}[r.metric]
    name = {'DMR (pp)': 'DMR', 'mean_rt': 'Mean RT', 'p95_rt': 'P95 RT', 'p99_rt': 'P99 RT', 'bytes_per_task': 'Bytes/task', 'mean_loss': 'Mean loss', 'sched_util': 'Dispatcher util.'}[r.metric]
    if r.metric != 'DMR (pp)' and r.scenario == 'primary':
        continue
    d = 3 if r.metric in ('DMR (pp)', 'mean_loss') else 1
    ph = fmt_p(r.p_holm) if pd.notna(r.p_holm) else ''
    rows.append(f"| {r.scenario} | {r.cmp} | {name} ({unit}) | {r.m:+.{d}f} [{r.lo:+.{d}f}, {r.hi:+.{d}f}] | {fmt_p(r.p)} | {ph} |".replace(' ()', ''))
md['PAIRED'] = '\n'.join(rows)

# ---- sweep best points within budget
if os.path.exists(f'{S}/sweep.csv'):
    f = pd.read_csv(f'{S}/sweep.csv')
    rows = ['| Period | Policy | Setting | DMR (%) | Bytes/task | Queries (%) | P99 RT (ms) | Δ DMR vs Risk-cache (pp) |', sep([6, 14, 8, 14, 8, 8, 8, 18])]
    parname = {'QACA': 'η', 'Age-triggered': 'age', 'Random-query': 'p', 'Gap-query': 'gap'}
    for P in [1.0, 2.0]:
        x = f[(f.P == P) & (f.bytes <= 102.08)]
        for pol in ['Risk-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Age-triggered', 'Random-query', 'Gap-query', 'QACA']:
            g = x[x.policy == pol]
            b = g.loc[g.DMR.idxmin()]
            base = pol in ('Risk-cache', 'Prediction-EWM', 'Prediction-Kalman')
            setting = '—' if base else f"{parname[pol]} = {b.par:g}"
            dd = '—' if pol == 'Risk-cache' else f"{b['diff']:+.2f} [{b.diff_lo:+.2f}, {b.diff_hi:+.2f}]"
            rows.append(f"| {P:g} s | {pol} | {setting} | {b.DMR:.2f} [{b.DMR_lo:.2f}, {b.DMR_hi:.2f}] | {b.bytes:.1f} | {b.qr:.2f} | {b.p99:.0f} | {dd} |")
    md['SWEEP'] = '\n'.join(rows)

# ---- confirmation
if os.path.exists(f'{S}/confirm_family.csv'):
    cf = pd.read_csv(f'{S}/confirm.csv'); fam = pd.read_csv(f'{S}/confirm_family.csv'); plan = json.loads(_read_text('results/confirm_plan_v31.json'))
    rows = ['| Period | Policy (setting from the plan) | DMR (%) [95% CI] | Bytes/task | Queries (%) | Mean RT (ms) | P99 RT (ms) | Dispatcher util. (%) |', sep([6, 22, 18, 8, 8, 8, 8, 8])]
    pn = {'QACA': 'η', 'Age-triggered': 'age', 'Random-query': 'p', 'Gap-query': 'gap'}
    for _, r in cf[cf.policy.isin(['Risk-cache', 'QACA', 'Age-triggered', 'Random-query', 'Gap-query', 'Prediction-EWM', 'Prediction-Kalman',
                                    'QACA-wait-only', 'QACA-instant', 'QACA+EWM', 'QACA+Kalman'])].iterrows():
        key = r.policy if r.policy in pn else ('QACA' if r.policy.startswith('QACA') else None)
        st = f" ({pn[key]} = {plan[f'{r.P:g}'][key]:g})" if key else ''
        rows.append(f"| {r.P:g} s | {r.policy}{st} | {r.DMR} | {r.bytes:.1f} | {r.qr:.2f} | {r.mean_rt:.0f} | {r.p99:.0f} | {r.sched:.1f} |")
    md['CONFIRM'] = '\n'.join(rows)
    rows = ['| Period | Comparison | DMR difference (pp) [95% CI, 100,000 resamples] | Wilcoxon p | Holm p (12 comparisons) |', sep([6, 24, 24, 8, 8])]
    for _, r in fam.iterrows():
        rows.append(f"| {r.P:g} s | {r.cmp} | {r.m:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {fmt_p(r.p)} | {fmt_p(r.p_holm)} |")
    for _, r in cf[cf.policy.str.contains('control')].iterrows():
        rows.append(f"| {r.P:g} s | {r.policy.replace(' (control, unadjusted)', '')} (control) | {r.DMR} | {fmt_p(r.p)} | — |")
    md['CONFIRM_FAM'] = '\n'.join(rows)
    rows = ['| Period | Metric | QACA − Risk-cache [95% CI] | Wilcoxon p |', sep([6, 14, 22, 8])]
    for _, r in cf[cf.policy.str.startswith('QACA - Risk-cache [')].iterrows():
        m = r.policy.split('[')[1].rstrip(']')
        nm = {'mean_rt': 'Mean RT (ms)', 'p95_rt': 'P95 RT (ms)', 'p99_rt': 'P99 RT (ms)', 'bytes_per_task': 'Bytes/task', 'sched_util': 'Dispatcher util. (pp)'}[m]
        rows.append(f"| {r.P:g} s | {nm} | {r.DMR} | {fmt_p(r.p)} |")
    md['CONFIRM_SEC'] = '\n'.join(rows)
    eq = pd.read_csv(f'{S}/confirm_eqcost.csv')
    rows = ['| Period | Comparison | Settings (QACA η / Gap threshold) | Bytes/task (a / b) | DMR (%) (a / b) | Δ DMR (pp) | Δ P99 RT (ms) | Δ dispatcher util. (pp) |', sep([6, 22, 12, 10, 10, 16, 14, 12])]
    for _, r in eq.iterrows():
        st = f"{r.setting_a:g} / {r.setting_b:g}"
        rows.append(f"| {r.P:g} s | {r.cmp} | {st} | {r.bytes_a:.1f} / {r.bytes_b:.1f} | {r.dmr_a:.2f} / {r.dmr_b:.2f} | {r.dmr:+.2f} [{r.dmr_lo:+.2f}, {r.dmr_hi:+.2f}] | {r.p99:+.1f} [{r.p99_lo:+.1f}, {r.p99_hi:+.1f}] | {r.sched:+.1f} [{r.sched_lo:+.1f}, {r.sched_hi:+.1f}] |")
    md['EQCOST'] = '\n'.join(rows)

# ---- robustness
if os.path.exists(f'{S}/robust.csv'):
    rb = pd.read_csv(f'{S}/robust.csv')
    lab = {'primary': 'Primary (reference)', 'light_fresh': 'Light load, fresh (ρ = 0.3, P = 0.05 s)', 'heavy': 'Heavy load (ρ = 0.6)',
           'heavy_stale': 'Heavy load, stale (ρ = 0.6, P = 1 s)', 'poisson': 'Poisson arrivals', 'noisy': 'Noisy telemetry (15%)',
           'expensive_query': 'Expensive query (RTT × 3)', 'cheap_query': 'Cheap query (RTT × 0.3)', 'large': 'Large node count (M = 50)†'}
    rows = ['| Scenario | Comp. / res. (%) | QACA DMR (%) | Risk-cache DMR (%) | QACA − Risk-cache (pp) | Best baseline | QACA − best (pp) | QACA queries (%) | Oracle DMR (%) |',
            sep([22, 8, 14, 14, 16, 12, 16, 7, 7])]
    for _, r in rb.iterrows():
        rows.append(f"| {lab[r.scenario]} | {r.compute:.0f} / {r.reserved:.0f} | {r.qaca} | {r.risk} | {r.diff_risk} | {r.best} | {r.diff_best} | {r.qr:.2f} | {r.oracle:.1f} |")
    md['ROBUST'] = '\n'.join(rows)

# ---- ablation
if os.path.exists(f'{S}/ablation.csv'):
    ab = pd.read_csv(f'{S}/ablation.csv')
    for sc in ['primary', 'stale']:
        rows = ['| Variant | DMR (%) | P95 (ms) | Bytes/task | Queries (%) | Screened (%) | Dispatcher util. (%) | Δ DMR vs QACA (pp) |', sep([26, 14, 6, 6, 6, 7, 7, 16])]
        for _, r in ab[ab.scenario == sc].iterrows():
            scr = '—' if pd.isna(r.screened) else f"{r.screened:.0f}"
            rows.append(f"| {r.variant} | {r.DMR} | {r.p95:.0f} | {r.bytes:.1f} | {r.qr:.2f} | {scr} | {r.sched:.1f} | {r['diff']} |")
        md['ABL_' + sc] = '\n'.join(rows)

# ---- K, S, RTT
if os.path.exists(f'{S}/ks.csv'):
    ks = pd.read_csv(f'{S}/ks.csv')
    rows = ['| Variation | QACA DMR (%) | Risk-cache DMR (%) | QACA − Risk-cache (pp) | QACA queries (%) | QACA decision time (µs) |', sep([18, 8, 8, 18, 8, 8])]
    for _, r in ks.iterrows():
        lab = {'ks_K': f'K = {r.K} (S = 8)', 'ks_S': f'S = {r.S} (K = 32)', 'rtt': f'RTT × {r.rtt_scale:g}'}[r.tag]
        rows.append(f"| {lab} | {r.qaca:.2f} | {r.risk:.2f} | {r['diff']} | {r.qr:.2f} | {r.cpu_us:.0f} |")
    md['KS'] = '\n'.join(rows)

# ---- scaling
if os.path.exists(f'{S}/scale.csv'):
    st = pd.read_csv(f'{S}/scale.csv')
    rows = ['| Design | M | Risk-cache util. modeled / implied (%) | QACA util. modeled / implied (%) | QACA-full util. modeled / implied (%) | QACA screened (%) | QACA DMR (%) | QACA-full DMR (%) | Risk-cache DMR (%) |',
            sep([10, 4, 10, 10, 10, 8, 8, 8, 8])]
    for des in ['util', 'arrival']:
        for M in [10, 25, 50, 100]:
            g = st[(st.design == des) & (st.M == M)].set_index('policy')
            if not len(g):
                continue
            fu = f"{g.loc['QACA-full', 'modeled']:.1f} / {g.loc['QACA-full', 'implied']:.1f}" if 'QACA-full' in g.index else 'not run'
            fd = f"{g.loc['QACA-full', 'DMR']:.1f}" if 'QACA-full' in g.index else '—'
            rows.append(f"| {'Fixed per-node load' if des == 'util' else 'Fixed arrival rate'} | {M} | {g.loc['Risk-cache', 'modeled']:.1f} / {g.loc['Risk-cache', 'implied']:.1f} | {g.loc['QACA', 'modeled']:.1f} / {g.loc['QACA', 'implied']:.1f} | {fu} | {g.loc['QACA', 'screened']:.1f} | {g.loc['QACA', 'DMR']:.1f} | {fd} | {g.loc['Risk-cache', 'DMR']:.1f} |")
    md['SCALE'] = '\n'.join(rows)

# ---- calibration
if os.path.exists(f'{S}/calibration.csv'):
    cal = pd.read_csv(f'{S}/calibration.csv')
    rows = ['| Runs | Policy | Nodes | Tasks | Predictions | Brier score | Mean predicted miss (%) | Observed miss (%) |', sep([12, 8, 8, 8, 11, 15, 14, 14])]
    lab = {'primary': 'main, primary', 'stale': 'main, stale', 'stale_P1': 'confirmation, P = 1 s', 'stale_P2': 'confirmation, P = 2 s'}
    for _, r in cal.iterrows():
        rows.append(f"| {lab[r.scenario]} | {r.policy} | {r.node} | {'queried' if r.queried else 'no query'} | {r.n:,} | {r.brier} | {r.mean_pred} | {r.mean_obs} |")
    md['CAL'] = '\n'.join(rows)
# ---- exploratory v3.1 additions
if os.path.exists(f'{S}/kcpu.csv'):
    kc = pd.read_csv(f'{S}/kcpu.csv'); c = json.loads(_read_text('results/cost_model.json'))
    import qaca_sim as qs
    rows = ['| Period | Configuration | Modeled decision time at M = 10 (µs) | DMR (%) | P99 RT (ms) | Bytes/task | Dispatcher util. (%) | QACA (K = 32) − this (pp) |', sep([6, 18, 10, 14, 8, 8, 8, 18])]
    for _, r in kc.iterrows():
        if r.config.startswith('Risk'):
            K = int(r.config.split('= ')[1]); cm = qs.cost_for('Risk-cache', 10, K); mt = sum(cm.values()) * 1e6
        else:
            K = int(r.config.split('= ')[1].split(' ')[0]); cm = qs.cost_for('QACA', 10, K); mt = (cm['plan'] + cm['choose']) * 1e6
        mt_s = f"{mt:.0f}" if r.config.startswith('Risk') else f"{mt:.0f} + {qs.cost_for('QACA', 10, K)['per_cand'] * 1e6:.0f} per candidate"
        d_ = '—' if pd.isna(r.get('qaca32_minus', np.nan)) else f"{r.qaca32_minus}"
        rows.append(f"| {r.P:g} s | {r.config} | {mt_s} | {r.DMR} | {r.p99:.0f} | {r.bytes:.1f} | {r.sched:.1f} | {d_} |")
    md['KCPU'] = '\n'.join(rows)
if os.path.exists(f'{S}/robust_stale.csv'):
    rs = pd.read_csv(f'{S}/robust_stale.csv')
    lab = {'rs_heavy': 'Heavy load (ρ = 0.6)', 'rs_poisson': 'Poisson arrivals', 'rs_noisy': 'Noisy telemetry (15%)',
           'rs_expensive_query': 'Expensive query (RTT × 3)', 'rs_cheap_query': 'Cheap query (RTT × 0.3)'}
    rows = ['| Stale scenario (P = 1 s) | QACA DMR (%) | Risk-cache DMR (%) | QACA − Risk-cache (pp) | Best baseline | QACA − best (pp) | QACA queries (%) | Extra bytes/task | Dispatcher util. (%) |',
            sep([18, 12, 12, 14, 10, 14, 6, 6, 6])]
    for _, r in rs.iterrows():
        rows.append(f"| {lab[r.scenario]} | {r.qaca} | {r.risk} | {r.diff_risk} | {r.best} | {r.diff_best} | {r.qr:.2f} | {r.bytes:.1f} | {r.sched:.1f} |")
    md['ROBUST_STALE'] = '\n'.join(rows)
if os.path.exists(f'{S}/fail.csv'):
    fl = pd.read_csv(f'{S}/fail.csv')
    rows = ['| Query failure probability | QACA DMR (%) | Risk-cache DMR (%) | QACA − Risk-cache (pp) | QACA queries (%) | Bytes/task | QACA P99 RT (ms) |', sep([10, 8, 8, 16, 8, 8, 8])]
    for _, r in fl.iterrows():
        rows.append(f"| {r.fail_prob:g} | {r.qaca:.2f} | {r.risk:.2f} | {r['diff']} | {r.qr:.2f} | {r.bytes:.1f} | {r.p99:.0f} |")
    md['FAIL'] = '\n'.join(rows)
json.dump(md, open(f'{S}/md_tables.json', 'w'), indent=1)
print(list(md.keys()))
