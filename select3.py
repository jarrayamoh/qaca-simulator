import pandas as pd, json, sys
name = sys.argv[1]; budget = 102.08115416178279
d = pd.read_csv('results/validation.csv'); dn = d[d.scenario == name]
g = lambda dd, tag, keys: dd[dd.tag == tag].groupby(keys)[['DMR', 'bytes_per_task', 'query_rate']].mean()
beta = float(g(dn, 'v_beta', ['beta']).DMR.idxmin())
def pick(tab):
    ok = tab[tab.bytes_per_task <= budget]; best = ok.DMR.min(); cand = ok[ok.DMR <= best + 0.001]
    return cand.bytes_per_task.idxmin()
qs = pick(g(dn, 'v_qaca', ['kappa', 'eta']))
kf = g(d[d.scenario.str.startswith(name + '_kf')], 'v_kf', ['kf_q', 'kf_r']); kfs = kf.DMR.idxmin()
for t, k in [('v_qaca', ['kappa', 'eta']), ('v_age', ['age_threshold']), ('v_rand', ['random_p']), ('v_gap', ['gap_threshold'])]:
    print(g(dn, t, k).round(4))
print(kf.round(4))
fr = dict(beta=beta, kappa=float(qs[0]), eta=float(qs[1]), age_threshold=float(pick(g(dn, 'v_age', ['age_threshold']))),
          random_p=float(pick(g(dn, 'v_rand', ['random_p']))), gap_threshold=float(pick(g(dn, 'v_gap', ['gap_threshold']))),
          kf_q=float(kfs[0]), kf_r=float(kfs[1]), budget_bytes_per_task=budget, delay_model='measured (M-dependent)',
          rule='beta, Kalman: min validation DMR; query policies: min validation DMR s.t. bytes/task <= 102; ties within 0.1 pp -> fewer bytes')
print(fr); json.dump(fr, open(f'results/frozen_{name}.json', 'w'), indent=1)
