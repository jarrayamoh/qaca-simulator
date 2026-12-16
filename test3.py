from experiments import *
from experiments import _key, MANIFEST_ONLY
stage = [a for a in sys.argv[1:] if not a.startswith('--')][0]
jobs = []
MAIN = ['RR', 'MCT-cache', 'Risk-cache', 'Prediction-EWM', 'Prediction-Kalman', 'Always-refresh', 'Age-triggered',
        'Random-query', 'Gap-query', 'QACA', 'QACA-full', 'Oracle-state']
if stage == 'main':
    for name in ['primary', 'stale']:
        cfg = frozen(name)
        for s in TEST_SEEDS:
            for p in MAIN:
                jobs.append((name, cfg, p, s, 'main', p in ('QACA-full', 'Risk-cache', 'QACA')))
    run_jobs(jobs, 'main')
elif stage == 'sweep':                         # exploratory: fixed reporting period, all query policies over budgets
    for P in [1.0, 2.0]:
        cfg = replace(frozen('stale'), P=P); sc = f'stale_P{P:g}'
        for s in TEST_SEEDS[:20]:
            for p in ['Risk-cache', 'Prediction-EWM', 'Prediction-Kalman']:
                jobs.append((sc, cfg, p, s, 'sweep', False))
            for eta in [0.15, 0.4, 1.0, 2.0, 3.0, 4.0]:
                jobs.append((sc, replace(cfg, eta=eta), 'QACA', s, 'sweep', False))
            for th in [0.5, 1.0, 1.5, 2.5]:
                jobs.append((sc, replace(cfg, age_threshold=th), 'Age-triggered', s, 'sweep', False))
            for rp in [0.003, 0.01, 0.03]:
                jobs.append((sc, replace(cfg, random_p=rp), 'Random-query', s, 'sweep', False))
            for g in [0.002, 0.01, 0.02, 0.03, 0.05, 0.1]:
                jobs.append((sc, replace(cfg, gap_threshold=g), 'Gap-query', s, 'sweep', False))
    run_jobs(jobs, 'sweep')
elif stage == 'plan':                          # versioned confirmation plan, written and hashed before any v6 confirmation seed
    import hashlib
    path = f'{OUT}/confirm_plan_v31.json'
    if os.path.exists(path) and not FORCE:
        sys.exit(f'ERROR: {path} exists; a confirmation plan is written once (use --force only before any confirmation run)')
    if os.path.exists(f'{OUT}/confirm_v31.csv'):
        sys.exit('ERROR: confirmation results already exist; the plan cannot be rewritten after confirmation runs')
    d = pd.read_csv(f'{OUT}/sweep.csv'); plan = {}
    BUDGET = 102.08115416178279
    par = {'QACA': 'eta', 'Age-triggered': 'age_threshold', 'Random-query': 'random_p', 'Gap-query': 'gap_threshold'}
    for P in [1.0, 2.0]:
        x = d[d.P == P]
        plan[f'{P:g}'] = {}; tabs = {}
        for pol, col in par.items():
            g = x[x.policy == pol].groupby(col)[['DMR', 'bytes_per_task', 'p99_rt', 'sched_util']].mean()   # average all seeds first
            assert (x[x.policy == pol].groupby(col).size() == 20).all(), 'incomplete sweep'
            tabs[pol] = g
            ok = g[g.bytes_per_task <= BUDGET]                                                            # then apply the budget
            best = ok.DMR.min(); cand = ok[ok.DMR <= best + 0.001]
            plan[f'{P:g}'][pol] = float(cand.bytes_per_task.idxmin())
        qb = tabs['QACA'].loc[plan[f'{P:g}']['QACA'], 'bytes_per_task']
        gb = tabs['Gap-query'].loc[plan[f'{P:g}']['Gap-query'], 'bytes_per_task']
        plan[f'{P:g}']['equal_cost'] = {
            'Gap-query_at_QACA_bytes': float((tabs['Gap-query'].bytes_per_task - qb).abs().idxmin()),
            'QACA_at_Gap_bytes': float((tabs['QACA'].bytes_per_task - gb).abs().idxmin())}
    plan['practical'] = dict(min_dmr_reduction_pp=0.5, max_extra_bytes_per_task=30.0, max_dispatcher_util=0.25,
                             note='unchanged from the v5 plan; declared before confirmation seeds 6001-6030 were run')
    plan['family'] = 'Holm over the twelve comparisons of QACA with Risk-cache, Age-triggered, Random-query, Gap-query, Prediction-EWM and Prediction-Kalman at P = 1 s and 2 s'
    plan['secondary'] = 'equal-cost comparisons (Gap-query at the bytes of QACA; QACA at the bytes of Gap-query) and controls: unadjusted, descriptive'
    plan['seeds'] = CONF2_SEEDS; plan['simulator'] = SIM_VERSION
    plan['selection_rule'] = 'per setting: mean over the 20 sweep seeds, then bytes/task <= 102.08; min mean DMR; ties within 0.1 pp -> fewer bytes'
    plan['written_at'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    txt = json.dumps(plan, indent=1)
    with open(path, 'w') as f:
        f.write(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    with open(path + '.sha256', 'w') as f:
        f.write(f'{h}  confirm_plan_v31.json\n')
    with open(f'{OUT}/plan_log.txt', 'a') as f:
        f.write(f"{plan['written_at']}  plan written, sha256 {h}\n")
    print(txt); print('sha256', h)
elif stage == 'confirm':
    import hashlib
    path = f'{OUT}/confirm_plan_v31.json'
    txt = open(path).read(); h = hashlib.sha256(txt.encode()).hexdigest()
    if open(path + '.sha256').read().split()[0] != h:
        sys.exit('ERROR: the confirmation plan does not match its recorded hash')
    if not MANIFEST_ONLY:
        with open(f'{OUT}/plan_log.txt', 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  confirmation started with plan sha256 {h}\n")
    plan = json.loads(txt)
    for P in [1.0, 2.0]:
        pp = plan[f'{P:g}']; cfg = replace(frozen('stale'), P=P); sc = f'stale_P{P:g}'
        qc = replace(cfg, eta=pp['QACA']); ec = pp['equal_cost']
        for s in CONF2_SEEDS:
            jobs += [(sc, cfg, 'Risk-cache', s, 'confirm', True), (sc, qc, 'QACA', s, 'confirm', True),
                     (sc, qc, 'QACA-wait-only', s, 'confirm', False), (sc, qc, 'QACA-instant', s, 'confirm', False),
                     (sc, qc, 'QACA+EWM', s, 'confirm', False), (sc, qc, 'QACA+Kalman', s, 'confirm', False),
                     (sc, replace(cfg, age_threshold=pp['Age-triggered']), 'Age-triggered', s, 'confirm', False),
                     (sc, replace(cfg, random_p=pp['Random-query']), 'Random-query', s, 'confirm', False),
                     (sc, replace(cfg, gap_threshold=pp['Gap-query']), 'Gap-query', s, 'confirm', False),
                     (sc, cfg, 'Prediction-EWM', s, 'confirm', False), (sc, cfg, 'Prediction-Kalman', s, 'confirm', False),
                     (sc, replace(cfg, gap_threshold=ec['Gap-query_at_QACA_bytes']), 'Gap-query', s, 'confirm_eqcost', False),
                     (sc, replace(cfg, eta=ec['QACA_at_Gap_bytes']), 'QACA', s, 'confirm_eqcost', False)]
    jobs = list({_key(j[0], j[1], j[2], j[3], j[4]): j for j in jobs}.values())   # an equal-cost setting may coincide with a plan setting
    run_jobs(jobs, 'confirm_v31')
elif stage == 'design':
    cfg = frozen('stale')
    for s in TEST_SEEDS[:20]:
        for P in [0.25, 0.5, 1.0, 2.0]:
            jobs.append((f'stale_P{P:g}', replace(cfg, P=P), 'Risk-cache', s, 'design_periodic', False))
        for dl in [0.02, 0.05, 0.1, 0.2]:
            jobs.append((f'stale_push{dl:g}', replace(cfg, P=2.0, push_delta=dl), 'Risk-cache', s, 'design_push', False))
        for P in [0.5, 1.0, 2.0]:
            for eta in [0.4, 1.0, 2.0]:
                jobs.append((f'stale_P{P:g}', replace(cfg, P=P, eta=eta), 'QACA', s, 'design_qaca', False))
    run_jobs(jobs, 'design')
elif stage == 'robust':
    cfg = frozen('primary')
    scen = {'light_fresh': dict(rho=0.3, P=0.05), 'heavy': dict(rho=0.6), 'heavy_stale': dict(rho=0.6, P=1.0, tel_delay=(0.1, 0.3)),
            'poisson': dict(bursty=False), 'noisy': dict(noise=0.15), 'expensive_query': dict(rtt_scale=3.0), 'cheap_query': dict(rtt_scale=0.3)}
    pols = ['Risk-cache', 'Age-triggered', 'Gap-query', 'QACA', 'Oracle-state']
    for sc, v in scen.items():
        for s in TEST_SEEDS[:20]:
            for p in pols:
                jobs.append((sc, replace(cfg, **v), p, s, 'robust', False))
    c = replace(cfg, n_edge=40, n_cloud=10, warmup=5, measure=10)
    for s in TEST_SEEDS[:10]:
        for p in pols:
            jobs.append(('large', c, p, s, 'robust', False))
    run_jobs(jobs, 'robust')
elif stage == 'ablation':
    for name in ['primary', 'stale']:
        cfg = frozen(name)
        for s in TEST_SEEDS:
            jobs += [(name, cfg, 'QACA-no-uncertainty', s, 'abl', False), (name, replace(cfg, kappa=0.0), 'QACA', s, 'abl_kappa0', False),
                     (name, replace(cfg, queue_aware=False), 'QACA', s, 'abl_noqueue', False), (name, cfg, 'QACA-topB', s, 'abl', False),
                     (name, cfg, 'QACA-Ud', s, 'abl', False)]
    run_jobs(jobs, 'ablation')
elif stage == 'ks':
    cfg = frozen('stale')
    for s in TEST_SEEDS[:10]:
        for K in [8, 32, 64]:
            for p in ['Risk-cache', 'QACA']:
                jobs.append(('stale', replace(cfg, K=K), p, s, 'ks_K', False))
        for S in [4, 16]:
            jobs.append(('stale', replace(cfg, S=S), 'QACA', s, 'ks_S', False))
        for rs in [0.3, 3.0]:
            for p in ['Risk-cache', 'QACA']:
                jobs.append((f'stale_rtt{rs:g}', replace(cfg, rtt_scale=rs), p, s, 'rtt', False))
    run_jobs(jobs, 'ks')
elif stage == 'scale':
    for M in [10, 25, 50, 100]:
        ne = int(M * 0.8)
        base = replace(frozen('primary'), n_edge=ne, n_cloud=M - ne, warmup=3, measure=6)
        for mode, rho in [('util', 0.45), ('arrival', 0.45 * 10 / M)]:
            for s in TEST_SEEDS[:5]:
                for p in ['Risk-cache', 'QACA'] + (['QACA-full'] if M <= 50 else []):
                    jobs.append((f'scale{M}_{mode}', replace(base, rho=rho), p, s, 'scale_' + mode, False))
    run_jobs(jobs, 'scale')
elif stage == 'kcpu':                           # exploratory: a better no-query estimator under the same CPU as QACA
    base = frozen('stale')
    val = []
    for s in VAL_SEEDS:                            # retune QACA's threshold at K = 64 separately (kappa kept)
        for eta in [0.4, 1.0, 2.0]:
            val.append(('stale', replace(base, K=64, eta=eta), 'QACA', s, 'v_qacaK64', False))
    dv = run_jobs(val, 'validation', label='validation_kcpu')
    g = dv[(dv.tag == 'v_qacaK64')].groupby('eta')[['DMR', 'bytes_per_task']].mean()
    ok = g[g.bytes_per_task <= 102.08115416178279]; eta64 = float(ok.DMR.idxmin())
    json.dump(dict(eta_K64=eta64, table=g.reset_index().to_dict('records')), open(f'{OUT}/kcpu_retune.json', 'w'), indent=1)
    for P in [1.0, 2.0]:
        cfg = replace(base, P=P); sc = f'stale_P{P:g}'
        for s in TEST_SEEDS[:20]:
            for K in [128, 512, 1024, 2048]:
                jobs.append((sc, replace(cfg, K=K), 'Risk-cache', s, 'kcpu', False))
            jobs.append((sc, replace(cfg, K=64, eta=eta64), 'QACA', s, 'kcpu', False))
    run_jobs(jobs, 'kcpu')
elif stage == 'robust_stale':                  # exploratory: the stale (active) settings under scenario shift
    cfg = frozen('stale')
    scen = {'rs_heavy': dict(rho=0.6), 'rs_poisson': dict(bursty=False), 'rs_noisy': dict(noise=0.15),
            'rs_expensive_query': dict(rtt_scale=3.0), 'rs_cheap_query': dict(rtt_scale=0.3)}
    for sc, v in scen.items():
        for s in TEST_SEEDS[:10]:
            for p in ['Risk-cache', 'Age-triggered', 'Gap-query', 'QACA', 'Oracle-state']:
                jobs.append((sc, replace(cfg, **v), p, s, 'robust_stale', False))
    run_jobs(jobs, 'robust_stale')
elif stage == 'fail':                          # exploratory: query failures (a failed query still costs its RTT and bytes)
    cfg = frozen('stale')
    for fp in [0.05, 0.15]:
        for s in TEST_SEEDS[:10]:
            for p in ['Risk-cache', 'QACA']:
                jobs.append((f'stale_fail{fp:g}', replace(cfg, fail_prob=fp), p, s, 'fail', False))
    run_jobs(jobs, 'fail')
print('stage', stage, 'done')
