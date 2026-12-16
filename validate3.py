from experiments import *
name = sys.argv[1]
base = PRIMARY if name == 'primary' else STALE
jobs = [(name, replace(base, beta=b), 'Risk-cache', s, 'v_beta', False) for s in VAL_SEEDS for b in [1.0, 3.0, 10.0]]
d = run_jobs(jobs, 'validation', label=f'validation_{name}_beta')
b = d[(d.tag == 'v_beta') & (d.scenario == name)].groupby('beta').DMR.mean(); beta = float(b.idxmin()); print(b)
P = replace(base, beta=beta); jobs = []
ages = [0.25, 0.35, 0.5] if name == 'primary' else [0.75, 1.0, 1.5]
for s in VAL_SEEDS:
    for kap in [0.05, 0.2, 1.0]:
        for eta in [0.15, 0.4, 1.0, 2.0]:
            jobs.append((name, replace(P, kappa=kap, eta=eta), 'QACA', s, 'v_qaca', False))
    for th in ages:
        jobs.append((name, replace(P, age_threshold=th), 'Age-triggered', s, 'v_age', False))
    for rp in [0.003, 0.01, 0.03]:
        jobs.append((name, replace(P, random_p=rp), 'Random-query', s, 'v_rand', False))
    for g in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
        jobs.append((name, replace(P, gap_threshold=g), 'Gap-query', s, 'v_gap', False))
    for kq in [1e-5, 1e-4, 1e-3]:
        for kr in [1e-3, 1e-2]:
            jobs.append((f'{name}_kf{kq:g}_{kr:g}', replace(P, kf_q=kq, kf_r=kr), 'Prediction-Kalman', s, 'v_kf', False))
run_jobs(jobs, 'validation', label=f'validation_{name}_grids'); print('done', name)
