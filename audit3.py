"""Screening audit on frozen decision states, simulator v3.1.

Two evaluation modes per state. Frozen: no decision time is charged (cost = None), so both branches are evaluated at the

def _read_text(p):
    with open(p) as f_:
        return f_.read()


planning epoch; this isolates the screen from timing. Operational: the modeled lookahead and choice times of the policy
that produced the state are charged, with the epochs of Algorithm 1 (send epoch after the survivors' lookahead), so the
reference and the implemented estimates are evaluated at the epochs the deployed policy would use."""
from experiments import *


def need_file(p):
    if not os.path.exists(p):
        sys.exit(f'ERROR: {p} is missing; run the plan stage first')
    return p


import types
from multiprocessing import Pool as _Pool

plan = json.loads(_read_text(need_file(f'{OUT}/confirm_plan_v31.json')))
fs = frozen('stale')
CONFIGS = {'screened_P1_conf': ('QACA', replace(fs, eta=plan['1']['QACA'])),
           'full_stale_frozen': ('QACA-full', fs),
           'full_heavy_stale': ('QACA-full', replace(fs, rho=0.6))}
STATES = []


class Grab(q.QACA):
    every = 40
    def plan(self, task, t, view):
        if self.task_id % self.every == 0 and self.cfg.warmup <= task[0] < self.cfg.warmup + self.cfg.measure:
            STATES.append(dict(task=task, t=t, cache=view.cache.copy(), est=view.est_tail.copy(), W=self.wait_inv_d,
                               seed=self.seed, tid=self.task_id, tr=self.tr, cfg=self.cfg, conf=self.conf))
        return super().plan(task, t, view)


class GrabFull(Grab):
    screening = False


q.POLICIES['grab-QACA'] = Grab; q.POLICIES['grab-QACA-full'] = GrabFull
q.COST_MODEL.setdefault('_alias', {}).update({'grab-QACA': 'QACA', 'grab-QACA-full': 'QACA'})
for cname, (pol, cfg) in CONFIGS.items():
    libs = lib_for(cname, cfg)
    for s in AUDIT_SEEDS:
        Grab.conf = cname; GrabFull.conf = cname
        q.run(cfg, s, 'grab-' + pol, libs)
print('states', len(STATES), flush=True)


class Eval(q.QACAFull):
    audit_ud = True


def evaluate(st, c, salt, mode='frozen', n_ep=None):
    v = types.SimpleNamespace(cache=st['cache'], est_tail=st['est'], fc_err=0.0, kf_x=0.0)
    v.qhat = lambda tt, e=st['est']: np.maximum(0.0, e - tt)
    p = Eval(c, st['tr'], LIBS[st['conf']])
    p.begin(st['tid'], st['seed'] + salt, v)
    p.wait_inv_d = st['W']
    M = len(st['cache'])
    p.cost = None if mode == 'frozen' else q.cost_for('QACA', M)     # operational: the deployed policy's K = 32 costs
    p.epoch_n = n_ep
    p.plan(st['task'], st['t'], v)
    return p.audit


def rows_for(st, idx, mode):
    cfg = st['cfg']; M = len(st['cache']); f = cfg.fail_prob
    imp0 = evaluate(st, cfg, 0, 'frozen')
    if mode == 'frozen':
        n_ep = None
    else:                                    # survivors of the policy that produced the state
        n_ep = int((imp0['U'] > cfg.eta).sum()) if st['conf'].startswith('screened') else M
    ref = evaluate(st, replace(cfg, K=2048, S=256), 0, mode, n_ep)
    imp = imp0 if mode == 'frozen' else evaluate(st, cfg, 0, mode, n_ep)
    var_K = {K: evaluate(st, replace(cfg, K=K, S=64), 0, mode, n_ep) for K in (32, 128, 512)} if mode == 'frozen' else {}
    var_S = {S: evaluate(st, replace(cfg, K=2048, S=S), 0, mode, n_ep) for S in (8, 32, 64)} if mode == 'frozen' else {}
    Upop = (1 - f) * (np.hypot(ref['gap'], ref['sd_raw']) - ref['gap']) / 2 - ref['price']
    Gref = np.array([ref['best'] - ref['V'][j] for j in range(M)])
    near = np.flatnonzero(np.abs(Gref - cfg.eta) < 0.25)
    reps = [evaluate(st, replace(cfg, K=2048, S=256), salt, mode, n_ep) for salt in (1, 2, 3)] if len(near) else []
    out = []
    for j in range(M):
        Gr = Gref[j]; Gi = imp['best'] - imp['V'][j]
        row = dict(mode=mode, conf=st['conf'], seed=st['seed'], state=idx, j=j, tier=int(st['tr'].tier[j]),
                   age=st['t'] - st['cache'][j, 0], eta=cfg.eta, n_epoch=n_ep if n_ep is not None else -1,
                   G_ref=Gr, U_pop=Upop[j], Ud_pop=ref['Ud_raw'][j], G_hat=Gi, U_hat=imp['U'][j], Ud_hat=imp['Ud'][j],
                   Jstar_err=imp['best'] - ref['best'], V_err=imp['V'][j] - ref['V'][j],
                   meanY_minus_J=float(ref['Y'][j].mean() - ref['Jr_self'][j]), varY=float(ref['Y'][j].var()),
                   EVar=ref['EVar'][j], sigma2=float(ref['sd_raw'][j] ** 2))
        if j in near:
            g = [Gr] + [a_['best'] - a_['V'][j] for a_ in reps]
            row['G_ref_rep_sd'] = float(np.std(g, ddof=1)); row['G_ref_rep_flip'] = bool(len({x > cfg.eta for x in g}) > 1)
        for K, a_ in var_K.items():
            row[f'G_K{K}'] = a_['best'] - a_['V'][j]
        for S, a_ in var_S.items():
            row[f'G_S{S}'] = a_['best'] - a_['V'][j]
        out.append(row)
    return out


def one(idx):
    st = STATES[idx]
    return rows_for(st, idx, 'frozen') + rows_for(st, idx, 'operational')


with _Pool(2) as pool:
    rows = [r for rr in pool.imap_unordered(one, range(len(STATES)), chunksize=4) for r in rr]
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/audit_candidates.csv.gz', index=False, compression='gzip')
print('audit rows', len(df))
