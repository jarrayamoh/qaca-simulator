"""Analysis for simulator v3.1. Usage: python3 an3.py [section ...]; no argument runs every section.
Each section first checks its inputs against the stage manifests (an_common.load_stage) and stops with an error when a
CSV, a job, or a listed raw log is missing; it never skips a section silently."""
from an_common import *


def _read_text(p):
    with open(p) as f_:
        return f_.read()


ALL = ['main', 'sweep', 'confirm', 'design', 'robust', 'ablation', 'ks', 'scale', 'calib', 'audit', 'kcpu', 'robust_stale', 'fail']
want = sys.argv[1:] or [s for s in ALL]
OUT = {}
MAIN = ['RR', 'MCT-cache', 'Risk-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Always-refresh', 'Age-triggered',
        'Random-query', 'Gap-query', 'QACA', 'QACA-full', 'Oracle-state']
QCOMP = ['Risk-cache', 'Age-triggered', 'Random-query', 'Gap-query', 'Prediction-EWM', 'Prediction-Kalman']
CONTROLS = ['QACA-wait-only', 'QACA-instant', 'QACA+EWM', 'QACA+Kalman']


def add_implied(d):
    """Modeled dispatcher utilization and the utilization implied by the measured Python decision time."""
    meas = np.array([measure_len(t, s) for t, s in zip(d.tag, d.scenario)])
    lam = d.N / meas
    d['qwait_util'] = lam * d.query_wait_ms / 1000
    d['modeled_compute_util'] = d.sched_util - d.qwait_util
    d['implied_compute_util'] = lam * (d.cpu_mean_ms + 0.0149) / 1000     # + measured bookkeeping (accept + dispatch)
    return d


# ---------------------------------------------------------------- main
if 'main' in want:
    main = add_implied(load_stage('main.csv'))
    rows = []
    for sc in ['primary', 'stale']:
        d = main[main.scenario == sc]
        for p in MAIN:
            x = d[d.policy == p]
            if not len(x):
                continue
            r = dict(scenario=sc, policy=p, n=len(x))
            for c, k, dg in [('DMR', 100, 2), ('mean_rt', 1, 0), ('p95_rt', 1, 0), ('p99_rt', 1, 0), ('bytes_per_task', 1, 1),
                             ('cohort_query_bytes_per_task', 1, 1), ('query_rate', 100, 2), ('mean_loss', 1, 3),
                             ('sched_util', 100, 1), ('modeled_compute_util', 100, 1), ('implied_compute_util', 100, 1),
                             ('compute_util', 100, 1), ('reserved_occ', 100, 1), ('cpu_mean_ms', 1000, 0)]:
                m, lo, hi = boot(x[c] * k, f'{sc}|{p}|{c}')
                r[c] = ci(m, lo, hi, dg); r[c + '_m'] = m
            r['lib_fallback'] = x.lib_fallback.mean() * 100; r['fresh_fallback'] = x.fresh_fallback.mean() * 100
            r['drain_ok'] = bool((x.last_completion < x.exo_end).all())
            rows.append(r)
    t5 = pd.DataFrame(rows); t5.to_csv(f'{SUM}/table_main.csv', index=False)
    comp = []
    for sc in ['primary', 'stale']:
        d = main[main.scenario == sc]; fam = []
        for b in ['Risk-cache', 'Age-triggered']:
            m, lo, hi, p, n = paired(d, 'QACA', b, key=sc); fam.append(dict(scenario=sc, cmp=f'QACA - {b}', metric='DMR (pp)', m=m, lo=lo, hi=hi, p=p, n=n))
        for r_, a in zip(fam, holm([r['p'] for r in fam])):
            r_['p_holm'] = a
        comp += fam
        for b in ['MCT-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Random-query', 'Gap-query', 'QACA-full']:
            m, lo, hi, p, n = paired(d, 'QACA', b, key=sc); comp.append(dict(scenario=sc, cmp=f'QACA - {b}', metric='DMR (pp)', m=m, lo=lo, hi=hi, p=p, n=n))
        for col, s_ in [('mean_rt', 1), ('p95_rt', 1), ('p99_rt', 1), ('bytes_per_task', 1), ('mean_loss', 1), ('sched_util', 100)]:
            m, lo, hi, p, n = paired(d, 'QACA', 'Risk-cache', col, s_, key=sc); comp.append(dict(scenario=sc, cmp='QACA - Risk-cache', metric=col, m=m, lo=lo, hi=hi, p=p, n=n))
    pc = pd.DataFrame(comp); pc.to_csv(f'{SUM}/paired_main.csv', index=False)
    print(t5[['scenario', 'policy', 'DMR', 'p99_rt', 'bytes_per_task', 'query_rate', 'sched_util', 'implied_compute_util', 'compute_util', 'reserved_occ', 'drain_ok']].to_string())
    print(pc.round(4).to_string())

# ---------------------------------------------------------------- exploratory fixed-P sweep


def par_of(r):
    return {'QACA': r.eta, 'Age-triggered': r.age_threshold, 'Random-query': r.random_p, 'Gap-query': r.gap_threshold}.get(r.policy, 0.0)


if 'sweep' in want:
    d = load_stage('sweep.csv'); d['par'] = d.apply(par_of, axis=1)
    rows = []
    for P in [1.0, 2.0]:
        x = d[d.P == P]
        ref = x[x.policy == 'Risk-cache'].set_index('seed').DMR
        for (pol, par), g in x.groupby(['policy', 'par']):
            gs = g.set_index('seed').DMR; s = ref.index.intersection(gs.index)
            m, lo, hi = boot((gs[s] - ref[s]).values * 100, f'sweep|{P}|{pol}|{par}')
            dm, dlo, dhi = boot(g.DMR * 100, f'sweepd|{P}|{pol}|{par}')
            rows.append(dict(P=P, policy=pol, par=par, n=len(g), DMR=dm, DMR_lo=dlo, DMR_hi=dhi, bytes=g.bytes_per_task.mean(),
                             qr=g.query_rate.mean() * 100, p99=g.p99_rt.mean(), sched=g.sched_util.mean() * 100,
                             diff=m, diff_lo=lo, diff_hi=hi))
    fp = pd.DataFrame(rows); fp.to_csv(f'{SUM}/sweep.csv', index=False); print(fp.round(3).to_string())
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, P in zip(axs, [1.0, 2.0]):
        x = fp[fp.P == P]
        for pol in ['Risk-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Age-triggered', 'Random-query', 'Gap-query', 'QACA']:
            g = x[x.policy == pol].sort_values('bytes')
            ax.errorbar(g.bytes, g.DMR, yerr=[g.DMR - g.DMR_lo, g.DMR_hi - g.DMR], marker=MK[pol], ms=5, color=COL[pol],
                        capsize=2, lw=1.4, ls='none' if pol.startswith(('Risk', 'Pred')) else '-', label=pol)
        ax.axvline(102.08, color='#999999', lw=1, ls=':')
        ax.set_xscale('log'); ax.set_title(f'Fixed reporting period P = {P:g} s (20 seeds)')
        ax.set_xlabel('Telemetry bytes per measured task (log)'); ax.set_ylabel('DMR (% of measured tasks)')
        ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 80, 160, 320])); ax.xaxis.set_major_formatter(FixedFormatter(['5', '10', '20', '40', '80', '160', '320']))
        ax.xaxis.set_minor_locator(NullLocator())
    axs[0].legend(frameon=False, fontsize=7)
    fig.savefig(f'{FIG}/fig_sweep.png'); plt.close(fig)

# ---------------------------------------------------------------- confirmation (plan v3.1, seeds 6001-6030)
if 'confirm' in want:
    import hashlib
    ptxt = open(need(f'{R}/confirm_plan_v31.json')).read()
    if open(need(f'{R}/confirm_plan_v31.json.sha256')).read().split()[0] != hashlib.sha256(ptxt.encode()).hexdigest():
        sys.exit('ERROR: confirmation plan does not match its recorded hash')
    plan = json.loads(ptxt)
    dall = add_implied(load_stage('confirm_v31.csv'))
    d = dall[dall.tag == 'confirm']; eq = dall[dall.tag == 'confirm_eqcost']
    rows = []; fam = []; per_seed = []; eqrows = []
    for P in [1.0, 2.0]:
        x = d[d.P == P]
        for pol in ['Risk-cache', 'QACA'] + CONTROLS + QCOMP[1:]:
            g = x[x.policy == pol]
            rows.append(dict(P=P, policy=pol, n=len(g), DMR=ci(*boot(g.DMR * 100, f'conf|{P}|{pol}', B_CONF), 3),
                             bytes=g.bytes_per_task.mean(), cohort_q=g.cohort_query_bytes_per_task.mean(), qr=g.query_rate.mean() * 100,
                             mean_rt=g.mean_rt.mean(), p95=g.p95_rt.mean(), p99=g.p99_rt.mean(), sched=g.sched_util.mean() * 100,
                             implied=g.implied_compute_util.mean() * 100))
        for b in QCOMP:
            m, lo, hi, p, n = paired(x, 'QACA', b, key=f'conf{P}', nb=B_CONF)
            fam.append(dict(P=P, cmp=f'QACA - {b}', m=m, lo=lo, hi=hi, p=p, n=n))
            if b == 'Risk-cache':
                dd = paired_diff(x, 'QACA', b)
                per_seed.append(pd.DataFrame(dict(P=P, seed=dd.index, diff=dd.values)))
        for c in CONTROLS:
            m, lo, hi, p, n = paired(x, c, 'QACA', key=f'confc{P}', nb=B_CONF)
            rows.append(dict(P=P, policy=f'{c} - QACA (control, unadjusted)', n=n, DMR=sci(m, lo, hi, 3), p=p))
        for col in ['mean_rt', 'p95_rt', 'p99_rt', 'bytes_per_task', 'sched_util']:
            m, lo, hi, p, n = paired(x, 'QACA', 'Risk-cache', col, 100.0 if col == 'sched_util' else 1.0, key=f'conf{P}', nb=B_CONF)
            rows.append(dict(P=P, policy=f'QACA - Risk-cache [{col}]', n=n, DMR=sci(m, lo, hi, 2), p=p))
        # equal-cost comparisons (declared as secondary in the plan; unadjusted)
        ec = plan[f'{P:g}']['equal_cost']
        xe = pd.concat([x, eq[eq.P == P]])
        gq = xe[(xe.policy == 'Gap-query') & np.isclose(xe.gap_threshold, ec['Gap-query_at_QACA_bytes'])].drop_duplicates('seed').assign(policy='Gap@QACA')
        qg = xe[(xe.policy == 'QACA') & np.isclose(xe.eta, ec['QACA_at_Gap_bytes'])].drop_duplicates('seed').assign(policy='QACA@Gap')
        z = pd.concat([x[x.policy.isin(['QACA', 'Gap-query'])], gq, qg])
        for a_, b_, lab in [('QACA', 'Gap@QACA', 'QACA vs Gap-query at the bytes of QACA'), ('QACA@Gap', 'Gap-query', 'QACA at the bytes of Gap-query vs Gap-query')]:
            r_ = dict(P=P, cmp=lab, setting_a=(plan[f'{P:g}']['QACA'] if a_ == 'QACA' else ec['QACA_at_Gap_bytes']),
                      setting_b=(ec['Gap-query_at_QACA_bytes'] if b_ == 'Gap@QACA' else plan[f'{P:g}']['Gap-query']))
            for col, sc_, nm in [('DMR', 100, 'dmr'), ('p99_rt', 1, 'p99'), ('bytes_per_task', 1, 'bytes'), ('sched_util', 100, 'sched')]:
                m, lo, hi, p, n = paired(z, a_, b_, col, sc_, key=f'eq{P}|{lab}', nb=B_CONF)
                r_[nm] = m; r_[nm + '_lo'] = lo; r_[nm + '_hi'] = hi; r_[nm + '_p'] = p
            r_['bytes_a'] = z[z.policy == a_].bytes_per_task.mean(); r_['bytes_b'] = z[z.policy == b_].bytes_per_task.mean()
            r_['dmr_a'] = z[z.policy == a_].DMR.mean() * 100; r_['dmr_b'] = z[z.policy == b_].DMR.mean() * 100
            eqrows.append(r_)
    fam = pd.DataFrame(fam); fam['p_holm'] = holm(fam.p.values)
    pr = plan['practical']; prac = []
    for P in [1.0, 2.0]:
        r = fam[(fam.P == P) & (fam.cmp == 'QACA - Risk-cache')].iloc[0]
        x = d[d.P == P]
        eb = x[x.policy == 'QACA'].bytes_per_task.mean() - x[x.policy == 'Risk-cache'].bytes_per_task.mean()
        su = x[x.policy == 'QACA'].sched_util.mean()
        prac.append(dict(P=P, dmr_point=r.m, dmr_ci_hi=r.hi, p_holm=r.p_holm,
                         dmr_criterion=bool(r.hi < 0 and r.m <= -pr['min_dmr_reduction_pp']),
                         ci_excludes_threshold=bool(r.hi <= -pr['min_dmr_reduction_pp']),
                         extra_bytes=eb, bytes_ok=bool(eb <= pr['max_extra_bytes_per_task']), sched=su, sched_ok=bool(su <= pr['max_dispatcher_util'])))
    pd.DataFrame(rows).to_csv(f'{SUM}/confirm.csv', index=False); fam.to_csv(f'{SUM}/confirm_family.csv', index=False)
    pd.DataFrame(prac).to_csv(f'{SUM}/confirm_practical.csv', index=False); pd.DataFrame(eqrows).to_csv(f'{SUM}/confirm_eqcost.csv', index=False)
    print(pd.DataFrame(rows).to_string()); print(fam.round(4).to_string()); print(pd.DataFrame(prac).to_string())
    print(pd.DataFrame(eqrows).round(3).to_string())
    ps = pd.concat(per_seed)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for ax, P in zip(axs, [1.0, 2.0]):
        g = ps[ps.P == P].sort_values('diff')
        ax.bar(range(len(g)), g['diff'], color=np.where(g['diff'] < 0, COL['QACA'], COL['Risk-cache']), width=0.75)
        r = fam[(fam.P == P) & (fam.cmp == 'QACA - Risk-cache')].iloc[0]
        ax.axhline(r.m, color='#191919', lw=1); ax.axhspan(r.lo, r.hi, color='#999999', alpha=0.25, lw=0)
        ax.axhline(-pr['min_dmr_reduction_pp'], color='#191919', lw=1, ls=':')
        ax.set_title(f'P = {P:g} s: mean {r.m:+.2f} pp [{r.lo:+.2f}, {r.hi:+.2f}]')
        ax.set_xlabel('Confirmation seed (sorted)'); ax.set_xticks([])
    axs[0].set_ylabel('DMR difference, QACA − Risk-cache (pp)')
    fig.savefig(f'{FIG}/fig_confirm_seeds.png'); plt.close(fig)

# ---------------------------------------------------------------- free reporting design
if 'design' in want:
    d = load_stage('design.csv'); rows = []
    for (tag, P, dl, eta), g in d.groupby(['tag', 'P', 'push_delta', 'eta']):
        lab = {'design_periodic': 'Periodic', 'design_push': 'Push-on-change', 'design_qaca': 'Periodic + QACA'}[tag]
        dm, dlo, dhi = boot(g.DMR * 100, f'design|{tag}|{P}|{dl}|{eta}')
        rows.append(dict(design=lab, P=P, push_delta=dl, eta=eta, n=len(g), DMR=dm, DMR_lo=dlo, DMR_hi=dhi,
                         bytes=g.bytes_per_task.mean(), qr=g.query_rate.mean() * 100, p99=g.p99_rt.mean()))
    ds = pd.DataFrame(rows); ds.to_csv(f'{SUM}/design.csv', index=False); print(ds.round(3).to_string())
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for lab, col, mk in [('Periodic', COL['Periodic'], 's'), ('Push-on-change', COL['Push-on-change'], '*')]:
        g = ds[ds.design == lab].sort_values('bytes')
        ax.errorbar(g.bytes, g.DMR, yerr=[g.DMR - g.DMR_lo, g.DMR_hi - g.DMR], marker=mk, ms=6, color=col, capsize=2, label=lab)
    for P, ls in [(0.5, ':'), (1.0, '--'), (2.0, '-')]:
        g = ds[(ds.design == 'Periodic + QACA') & (ds.P == P)].sort_values('bytes')
        ax.errorbar(g.bytes, g.DMR, yerr=[g.DMR - g.DMR_lo, g.DMR_hi - g.DMR], marker='o', ms=5, color=COL['QACA'], ls=ls,
                    capsize=2, label=f'Periodic P = {P:g} s + QACA')
    ax.set_xscale('log'); ax.set_xlabel('Telemetry bytes per measured task (log)'); ax.set_ylabel('DMR (% of measured tasks)')
    ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 80, 160])); ax.xaxis.set_major_formatter(FixedFormatter(['5', '10', '20', '40', '80', '160']))
    ax.xaxis.set_minor_locator(NullLocator()); ax.legend(frameon=False, fontsize=7)
    fig.savefig(f'{FIG}/fig_design.png'); plt.close(fig)

# ---------------------------------------------------------------- robustness
if 'robust' in want:
    rb = load_stage('robust.csv'); main = load_stage('main.csv')
    pm = main[(main.scenario == 'primary') & main.policy.isin(rb.policy.unique()) & main.seed.isin(rb.seed.unique())]
    rb = pd.concat([rb, pm]); rows = []
    for sc in ['primary', 'light_fresh', 'heavy', 'heavy_stale', 'poisson', 'noisy', 'expensive_query', 'cheap_query', 'large']:
        d = rb[rb.scenario == sc]
        if not len(d):
            continue
        q = d[d.policy == 'QACA']
        m, lo, hi, p, n = paired(d, 'QACA', 'Risk-cache', key=f'rob|{sc}')
        best = d[d.policy.isin(['Risk-cache', 'Age-triggered', 'Gap-query'])].groupby('policy').DMR.mean().idxmin()
        mb, lob, hib, pb, _ = paired(d, 'QACA', best, key=f'robb|{sc}')
        rows.append(dict(scenario=sc, n=n, qaca=ci(*boot(q.DMR * 100, f'rob|{sc}|QACA'), 2),
                         risk=ci(*boot(d[d.policy == 'Risk-cache'].DMR * 100, f'rob|{sc}|Risk'), 2), diff_risk=sci(m, lo, hi), p_risk=p,
                         best=best, diff_best=sci(mb, lob, hib), p_best=pb, qr=q.query_rate.mean() * 100, sched=q.sched_util.mean() * 100,
                         oracle=d[d.policy == 'Oracle-state'].DMR.mean() * 100, compute=d[d.policy == 'Risk-cache'].compute_util.mean() * 100,
                         reserved=d[d.policy == 'Risk-cache'].reserved_occ.mean() * 100))
    rt = pd.DataFrame(rows); rt.to_csv(f'{SUM}/robust.csv', index=False); print(rt.to_string())

# ---------------------------------------------------------------- ablation
if 'ablation' in want:
    ab = load_stage('ablation.csv'); main = load_stage('main.csv'); rows = []
    for sc in ['primary', 'stale']:
        mm = main[main.scenario == sc]; a = ab[ab.scenario == sc]; ref = mm[mm.policy == 'QACA'].set_index('seed').DMR
        var = [('QACA (approximate screen)', mm[mm.policy == 'QACA']), ('QACA-full (no screen)', mm[mm.policy == 'QACA-full']),
               ('QACA-Ud (Proposition 2 screen)', a[a.policy == 'QACA-Ud']), ('QACA-topB (B = 3, no screen)', a[a.policy == 'QACA-topB']),
               ('No uncertainty (K = 1, zero residual)', a[a.policy == 'QACA-no-uncertainty']), ('No queries (Risk-cache)', mm[mm.policy == 'Risk-cache']),
               ('No byte price (kappa = 0)', a[a.tag == 'abl_kappa0']), ('No queue term in price', a[a.tag == 'abl_noqueue'])]
        for name, x in var:
            xs = x.set_index('seed').DMR; s = ref.index.intersection(xs.index)
            m, lo, hi = boot((xs[s] - ref[s]).values * 100, f'abl|{sc}|{name}')
            rows.append(dict(scenario=sc, variant=name, n=len(x), DMR=ci(*boot(x.DMR * 100, f'abl|{sc}|{name}|d'), 2),
                             p95=x.p95_rt.mean(), bytes=x.bytes_per_task.mean(), qr=x.query_rate.mean() * 100,
                             screened=x.screen_rate.mean() * 100 if x.screen_rate.notna().any() else np.nan,
                             cpu_us=x.cpu_mean_ms.mean() * 1000, sched=x.sched_util.mean() * 100,
                             diff='—' if name.startswith('QACA (') else sci(m, lo, hi)))
    at = pd.DataFrame(rows); at.to_csv(f'{SUM}/ablation.csv', index=False); print(at.to_string())

# ---------------------------------------------------------------- K, S, RTT
if 'ks' in want:
    k = load_stage('ks.csv'); rows = []
    for (tag, K, rs), g in k[k.tag.isin(['ks_K', 'rtt'])].groupby(['tag', 'K', 'rtt_scale']):
        m, lo, hi, p, n = paired(g, 'QACA', 'Risk-cache', key=f'ksp|{tag}|{K}|{rs}')
        q = g[g.policy == 'QACA']
        rows.append(dict(tag=tag, K=K, S=8, rtt_scale=rs, n=n, qaca=q.DMR.mean() * 100, risk=g[g.policy == 'Risk-cache'].DMR.mean() * 100,
                         diff=sci(m, lo, hi), p=p, qr=q.query_rate.mean() * 100, cpu_us=q.cpu_mean_ms.mean() * 1000))
    base = k[(k.tag == 'ks_K') & (k.K == 32)]
    for S in [4, 16]:
        g = pd.concat([k[(k.tag == 'ks_S') & (k.S == S)], base[base.policy == 'Risk-cache']])
        m, lo, hi, p, n = paired(g, 'QACA', 'Risk-cache', key=f'ksS|{S}'); q = g[g.policy == 'QACA']
        rows.append(dict(tag='ks_S', K=32, S=S, rtt_scale=1.0, n=n, qaca=q.DMR.mean() * 100, risk=g[g.policy == 'Risk-cache'].DMR.mean() * 100,
                         diff=sci(m, lo, hi), p=p, qr=q.query_rate.mean() * 100, cpu_us=q.cpu_mean_ms.mean() * 1000))
    kt = pd.DataFrame(rows); kt.to_csv(f'{SUM}/ks.csv', index=False); print(kt.to_string())

# ---------------------------------------------------------------- scaling: modeled versus measured-implied load
if 'scale' in want:
    sc = add_implied(load_stage('scale.csv')); rows = []
    for (tag, M, pol), g in sc.groupby(['tag', 'M', 'policy']):
        rows.append(dict(design=tag.replace('scale_', ''), M=M, policy=pol, n=len(g), DMR=g.DMR.mean() * 100, DMR_sd=g.DMR.std() * 100,
                         cpu_us=g.cpu_mean_ms.mean() * 1000, sched=g.sched_util.mean() * 100, modeled=g.modeled_compute_util.mean() * 100,
                         implied=g.implied_compute_util.mean() * 100, screened=g.screen_rate.mean() * 100, qr=g.query_rate.mean() * 100,
                         queue_ms=g.queue_wait_ms.mean()))
    st = pd.DataFrame(rows); st.to_csv(f'{SUM}/scale.csv', index=False); print(st.round(2).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ax, des, title in [(axs[0], 'util', 'Fixed per-node load (arrival rate ∝ M)'), (axs[1], 'arrival', 'Fixed arrival rate')]:
        for pol in ['Risk-cache', 'QACA', 'QACA-full']:
            g = st[(st.design == des) & (st.policy == pol)].sort_values('M')
            if not len(g):
                continue
            ax.plot(g.M, g.modeled, ls='-', marker=MK.get(pol, 'o'), color=COL[pol], label=f'{pol} (modeled)')
            ax.plot(g.M, g.implied, ls=':', marker=MK.get(pol, 'o'), mfc='white', color=COL[pol], label=f'{pol} (measured-implied)')
        ax.set_title(title); ax.set_xlabel('Number of nodes M'); ax.set_ylabel('Dispatcher computing utilization (%)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(f'{FIG}/fig_scale.png'); plt.close(fig)

# ---------------------------------------------------------------- calibration, chosen and unchosen nodes
if 'calib' in want:
    load_stage('main.csv'); load_stage('confirm_v31.csv')          # preflight, including every listed raw log
    recs = []
    for tag, csv in [('main', 'main.csv'), ('confirm', 'confirm_v31.csv')]:
        fs = raw_list(csv, ['Risk-cache', 'QACA'])
        if len(fs) != 120:
            sys.exit(f'ERROR: expected 120 raw logs of Risk-cache and QACA for {csv}, manifests list {len(fs)}')
        for f in fs:
            base = os.path.basename(f)[:-4]
            _, rest = base.split('_', 1)
            sc, pol, seed = rest.rsplit('_', 2)
            if pol not in ('Risk-cache', 'QACA'):
                continue
            z = np.load(f); r = z['tasks']; cf = z['cf']
            meas = set(r[r[:, 11] == 1, 0].astype(int).tolist())
            if not len(cf):
                sys.exit(f'ERROR: counterfactual log empty in {f}')
            M = (cf.shape[1] - 3) // 2
            keep = np.array([int(i) in meas for i in cf[:, 0]])
            cf = cf[keep]
            j = cf[:, 1].astype(int); qd = cf[:, 2] == 1
            pm = cf[:, 3:3 + M]; tm = cf[:, 3 + M:]
            ix = np.arange(len(cf))
            recs.append(pd.DataFrame(dict(tag=tag, scenario=sc, policy=pol, seed=int(seed), node='chosen', queried=qd, pm=pm[ix, j], miss=tm[ix, j])))
            mask = np.ones_like(pm, bool); mask[ix, j] = False
            recs.append(pd.DataFrame(dict(tag=tag, scenario=sc, policy=pol, seed=int(seed), node='unchosen', queried=np.repeat(qd, M - 1),
                                          pm=pm[mask], miss=tm[mask])))
    rc = pd.concat(recs); eps = 1e-3
    rc['brier'] = (rc.pm - rc.miss) ** 2
    rc['ll'] = -(rc.miss * np.log(rc.pm.clip(eps, 1 - eps)) + (1 - rc.miss) * np.log(1 - rc.pm.clip(eps, 1 - eps)))
    cal = []
    for (tag, sc, pol, node, qd), g in rc.groupby(['tag', 'scenario', 'policy', 'node', 'queried']):
        per = g.groupby('seed')[['brier', 'll', 'pm', 'miss']].mean()
        k = f'{tag}|{sc}|{pol}|{node}|{qd}'
        cal.append(dict(tag=tag, scenario=sc, policy=pol, node=node, queried=qd, n=len(g), seeds=len(per),
                        brier=ci(*boot(per.brier, 'b' + k), 4), logloss=ci(*boot(per.ll, 'l' + k), 4),
                        mean_pred=ci(*boot(per.pm * 100, 'p' + k), 2), mean_obs=ci(*boot(per.miss * 100, 'o' + k), 2)))
    cal = pd.DataFrame(cal); cal.to_csv(f'{SUM}/calibration.csv', index=False); print(cal.to_string())
    bins = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0001]; rel = []
    for (tag, sc, pol, node), g in rc[rc.tag == 'main'].groupby(['tag', 'scenario', 'policy', 'node']):
        for a, b in zip(bins[:-1], bins[1:]):
            m = (g.pm >= a) & (g.pm < b)
            if m.sum() >= 30:
                per = g[m].groupby('seed').miss.mean()
                mo, lo, hi = boot(per.values, f'rel|{sc}|{pol}|{node}|{a}')
                rel.append(dict(scenario=sc, policy=pol, node=node, lo=a, hi=min(b, 1), n=int(m.sum()), seeds=len(per),
                                pred=g[m].pm.mean(), obs=g[m].miss.mean(), obs_seed_mean=mo, ci_lo=lo, ci_hi=hi))
    rel = pd.DataFrame(rel); rel.to_csv(f'{SUM}/reliability.csv', index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, sc in zip(axs, ['primary', 'stale']):
        ax.plot([0, 1], [0, 1], color='#999999', lw=1, ls='--')
        for pol, node, ls in [('Risk-cache', 'chosen', '-'), ('QACA', 'chosen', '-'), ('QACA', 'unchosen', ':')]:
            r_ = rel[(rel.scenario == sc) & (rel.policy == pol) & (rel.node == node)]
            ax.errorbar(r_.pred, r_.obs_seed_mean, yerr=[r_.obs_seed_mean - r_.ci_lo, r_.ci_hi - r_.obs_seed_mean], marker=MK[pol],
                        ms=4, color=COL[pol], ls=ls, capsize=2, mfc='white' if node == 'unchosen' else COL[pol], label=f'{pol}, {node} nodes')
        ax.set_title({'primary': 'Primary (P = 0.2 s)', 'stale': 'Stale (P = 1 s)'}[sc])
        ax.set_xlabel('Predicted miss probability'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axs[0].set_ylabel('Observed miss frequency\n(mean of per-seed rates, 95% CI)'); axs[0].legend(frameon=False, fontsize=7)
    fig.savefig(f'{FIG}/fig_reliability.png'); plt.close(fig)

# ---------------------------------------------------------------- screening audit
if 'audit' in want:
    ac = pd.read_csv(need(f'{R}/audit_candidates.csv.gz')); res = {}
    if set(ac['mode'].unique()) != {'frozen', 'operational'}:
        sys.exit('ERROR: audit file lacks one of the two evaluation modes; rerun audit3.py')
    for (mode, conf), d in ac.groupby(['mode', 'conf']):
        eta = float(d.eta.iloc[0]); o = {'mode': mode, 'eta': eta, 'states': int(d.state.nunique()), 'seeds': int(d.seed.nunique()),
                                         'candidates': int(len(d))}
        o['states_per_seed'] = d.groupby('seed').state.nunique().to_dict()
        o['pop_exceed_U'] = float((d.G_ref > d.U_pop + 1e-9).mean()); o['pop_exceed_Ud'] = float((d.G_ref > d.Ud_pop + 1e-9).mean())
        o['false_screen_U'] = int(((d.G_ref > eta) & (d.U_hat <= eta)).sum()); o['false_screen_Ud'] = int(((d.G_ref > eta) & (d.Ud_hat <= eta)).sum())
        o['worth_querying'] = int((d.G_ref > eta).sum())
        o['states_with_worth'] = int(d[d.G_ref > eta].state.nunique()); o['seeds_with_worth'] = int(d[d.G_ref > eta].seed.nunique())
        o['false_screen_states'] = int(d[(d.G_ref > eta) & (d.U_hat <= eta)].state.nunique())
        o['screened_out_U'] = float((d.U_hat <= eta).mean()); o['screened_out_Ud'] = float((d.Ud_hat <= eta).mean())
        o['bias_G'] = float((d.G_hat - d.G_ref).mean()); o['bias_Jstar'] = float(d.Jstar_err.mean()); o['bias_V'] = float(d.V_err.mean())
        o['sd_G_err'] = float((d.G_hat - d.G_ref).std())
        o['per_task_G_overestimate_share'] = float((d.G_hat > d.G_ref).mean())
        if 'G_ref_rep_sd' in d:
            nr = d.dropna(subset=['G_ref_rep_sd'])
            o['near_eta_candidates'] = int(len(nr)); o['near_eta_ref_sd_median'] = float(nr.G_ref_rep_sd.median()) if len(nr) else None
            o['near_eta_ref_flips'] = int(nr.G_ref_rep_flip.astype(bool).sum()) if len(nr) else 0
        if mode == 'frozen':
            for K in (32, 128, 512):
                o[f'err_K{K}_mean'] = float((d[f'G_K{K}'] - d.G_ref).mean()); o[f'err_K{K}_sd'] = float((d[f'G_K{K}'] - d.G_ref).std())
            for S in (8, 32, 64):
                o[f'err_S{S}_mean'] = float((d[f'G_S{S}'] - d.G_ref).mean()); o[f'err_S{S}_sd'] = float((d[f'G_S{S}'] - d.G_ref).std())
        dd = d.assign(tv_ratio=(d.varY + d.EVar) / d.sigma2.replace(0, np.nan), agebin=pd.cut(d.age, [-1, 0.05, 0.2, 1.0, 1e9]))
        o['tv_ratio_by_tier_age'] = {f'{"edge" if t == 0 else "cloud"}|{a}': float(g.tv_ratio.median())
                                     for (t, a), g in dd.groupby(['tier', 'agebin'], observed=True) if len(g) >= 30}
        o['mean_bias_Y'] = float(d.meanY_minus_J.mean())
        reg = []
        for (seed, st), g in d.groupby(['seed', 'state']):
            Gr = g.G_ref.values; Gh = g.G_hat.values; Uh = g.U_hat.values
            opt_t = max(0.0, (Gr - eta).max()); opt_u = max(0.0, Gr.max())
            out = {'seed': seed}
            for lab, cand in [('screened', Uh > eta), ('full', np.ones(len(g), bool))]:
                if cand.any():
                    k = np.flatnonzero(cand)[np.argmax(Gh[cand])]; act = Gh[k] > eta
                else:
                    act = False; k = 0
                out[f'reg_t_{lab}'] = opt_t - ((Gr[k] - eta) if act else 0.0); out[f'reg_u_{lab}'] = opt_u - (Gr[k] if act else 0.0)
            reg.append(out)
        reg = pd.DataFrame(reg); ps = reg.groupby('seed').mean()
        for c in ['reg_t_screened', 'reg_t_full', 'reg_u_screened', 'reg_u_full']:
            o[c] = boot(ps[c].values, f'aud|{mode}|{conf}|{c}'); o[c + '_nonzero'] = float((reg[c] > 1e-12).mean())
        o['reg_t_screened_minus_full'] = boot((ps.reg_t_screened - ps.reg_t_full).values, f'aud|{mode}|{conf}|diff')
        res[f'{mode}|{conf}'] = o
    json.dump(res, open(f'{SUM}/audit.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
    d = ac[(ac['mode'] == 'frozen') & (ac.conf == 'full_stale_frozen')]
    lim = [-3, max(1.0, np.percentile(d.U_pop, 99.5))]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
    axs[0].scatter(d.U_pop, d.G_ref, s=3, alpha=0.3, color=COL['QACA'], linewidths=0)
    axs[0].plot(lim, lim, color='#191919', lw=1, ls='--'); axs[0].set_xlim(lim); axs[0].set_ylim(-3, lim[1])
    axs[0].set_xlabel('Bound $U_j$ (high-precision reference)'); axs[0].set_ylabel('Gain $G_j$ (high-precision reference)')
    axs[0].set_title(f'Bound check ({len(d):,} candidates)')
    eta = d.eta.iloc[0]
    axs[1].scatter(d.U_hat, d.G_ref, s=3, alpha=0.3, color=COL['Gap-query'], linewidths=0)
    axs[1].axvline(eta, color='#191919', lw=1, ls=':'); axs[1].axhline(eta, color='#191919', lw=1, ls=':')
    axs[1].set_xlim(lim); axs[1].set_ylim(-3, lim[1]); axs[1].set_xlabel('Implemented screen $\\hat U_j$')
    axs[1].set_ylabel('Gain $G_j$ (high-precision reference)')
    axs[1].set_title('Screen decisions (dotted lines: η)')
    fig.savefig(f'{FIG}/fig_audit.png'); plt.close(fig)

# ---------------------------------------------------------------- equal-CPU estimator (exploratory)
if 'kcpu' in want:
    kc = load_stage('kcpu.csv'); sw = load_stage('sweep.csv'); rt = json.loads(_read_text(need(f'{R}/kcpu_retune.json')))
    fr = json.loads(_read_text(need(f'{R}/frozen_stale.json'))); rows = []
    for P in [1.0, 2.0]:
        base = sw[(sw.P == P) & sw.seed.isin(kc.seed.unique())]
        ref = pd.concat([base[base.policy == 'Risk-cache'].assign(lab='Risk-cache K = 32'),
                         base[(base.policy == 'QACA') & np.isclose(base.eta, fr['eta'])].assign(lab='QACA K = 32')])
        x = kc[kc.P == P].copy(); x['lab'] = np.where(x.policy == 'QACA', 'QACA K = 64 (retuned)', 'Risk-cache K = ' + x.K.astype(str))
        z = pd.concat([ref, x]); z['policy'] = z['lab']
        for lab in sorted(z.lab.unique(), key=lambda s: (s.startswith('QACA'), int(s.split('K = ')[1].split(' ')[0]))):
            g = z[z.lab == lab]
            r_ = dict(P=P, config=lab, n=len(g), DMR=ci(*boot(g.DMR * 100, f'kcpu|{P}|{lab}'), 2), p99=g.p99_rt.mean(),
                      bytes=g.bytes_per_task.mean(), cpu_model_us=np.nan, sched=g.sched_util.mean() * 100)
            if lab != 'QACA K = 32':
                m, lo, hi, p, n = paired(z, 'QACA K = 32', lab, key=f'kcpu{P}'); r_['qaca32_minus'] = sci(m, lo, hi); r_['p'] = p
            rows.append(r_)
    kt = pd.DataFrame(rows); kt.to_csv(f'{SUM}/kcpu.csv', index=False); print(rt); print(kt.to_string())

# ---------------------------------------------------------------- stale settings under scenario shift (exploratory)
if 'robust_stale' in want:
    rs = load_stage('robust_stale.csv'); rows = []
    for sc, d in rs.groupby('scenario'):
        q_ = d[d.policy == 'QACA']; m, lo, hi, p, n = paired(d, 'QACA', 'Risk-cache', key=f'rs|{sc}')
        best = d[d.policy.isin(['Risk-cache', 'Age-triggered', 'Gap-query'])].groupby('policy').DMR.mean().idxmin()
        mb, lob, hib, pb, _ = paired(d, 'QACA', best, key=f'rsb|{sc}')
        rows.append(dict(scenario=sc, n=n, qaca=ci(*boot(q_.DMR * 100, f'rs|{sc}|Q'), 2), risk=ci(*boot(d[d.policy == 'Risk-cache'].DMR * 100, f'rs|{sc}|R'), 2),
                         diff_risk=sci(m, lo, hi), p_risk=p, best=best, diff_best=sci(mb, lob, hib), p_best=pb, qr=q_.query_rate.mean() * 100,
                         sched=q_.sched_util.mean() * 100, bytes=q_.bytes_per_task.mean() - d[d.policy == 'Risk-cache'].bytes_per_task.mean(),
                         oracle=d[d.policy == 'Oracle-state'].DMR.mean() * 100))
    pd.DataFrame(rows).to_csv(f'{SUM}/robust_stale.csv', index=False); print(pd.DataFrame(rows).to_string())

# ---------------------------------------------------------------- query failures (exploratory)
if 'fail' in want:
    fl = load_stage('fail.csv'); main = load_stage('main.csv'); rows = []
    m0 = main[(main.scenario == 'stale') & main.seed.isin(fl.seed.unique()) & main.policy.isin(['QACA', 'Risk-cache'])].assign(scenario='stale_fail0')
    for sc, d in pd.concat([m0, fl]).groupby('scenario'):
        m, lo, hi, p, n = paired(d, 'QACA', 'Risk-cache', key=f'fail|{sc}'); q_ = d[d.policy == 'QACA']
        rows.append(dict(fail_prob=float(sc.replace('stale_fail', '')), n=n, qaca=q_.DMR.mean() * 100, risk=d[d.policy == 'Risk-cache'].DMR.mean() * 100,
                         diff=sci(m, lo, hi), p=p, qr=q_.query_rate.mean() * 100, bytes=q_.bytes_per_task.mean(), p99=q_.p99_rt.mean()))
    pd.DataFrame(rows).sort_values('fail_prob').to_csv(f'{SUM}/fail.csv', index=False); print(pd.DataFrame(rows).to_string())
