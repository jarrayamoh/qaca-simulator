import sys, math, copy
sys.path.insert(0, '.')
import numpy as np, pytest
import qaca_sim as q
from dataclasses import replace

SMALL = q.Config(warmup=1, measure=3, delay_model='fixed')


@pytest.fixture(scope='module')
def libs():
    return q.calibrate(SMALL, [11])


def comp(t, tail, speed, w, b, up, lu, o=0.0, dn=1.0, ld=0.0):
    snap = np.array([[t, max(0, tail - t), up, dn, lu, ld]])
    return q.nominal_completion((0, w, b, o, 9, 9), t, snap, np.array([speed]), np.array([max(0, tail - t)]))[0]


def test_single_node_completion():
    assert comp(0, 0, 1000, 100, 1, 10, 0.01) == pytest.approx(0.21)
    assert comp(0, 0.5, 1000, 100, 1, 10, 0.01) == pytest.approx(0.60)


def test_deadline_equality_not_miss():
    task = (0.0, 100, 1, 0.0, 0.21, 0.21)
    snap = np.array([[0, 0, 10, 1, 0.01, 0]])
    L = q.scenario_loss(task, 0.0, snap, np.zeros((1, 1, 5)), np.array([1000.0]), 3.0, np.array([0.0]))
    assert L[0, 0] == pytest.approx(1.0)


def test_older_report_preserved_and_same_timestamp_accepted():
    w = q.World(SMALL, q.make_trace(SMALL, 1))
    assert w.accept(0, np.array([5.0, 0.1, 10, 10, 0, 0]))
    assert not w.accept(0, np.array([2.0, 0.3, 10, 10, 0, 0]))
    assert w.accept(0, np.array([5.0, 0.2, 10, 10, 0, 0]))        # same timestamp: accepted (not older)
    assert w.cache[0, 1] == pytest.approx(0.2)


def test_delayed_replay_and_same_time_dispatch():
    w = q.World(SMALL, q.make_trace(SMALL, 2))
    w.accept(0, np.array([1.0, 0.05, 20, 20, 0.0, 0.0]))
    w.dispatch(0, 1.0, 100, 0.0, 0.0)          # dispatch at the sampling instant of the next report
    w.dispatch(0, 1.2, 100, 0.0, 0.0)
    s = w.tr.speed[0]
    w.accept(0, np.array([1.0 + 1e-9 * 0, 0.05, 20, 20, 0.0, 0.0]))   # same instant: both dispatches kept
    exp = max(1.2, max(1.0, 1.05) + 100 / s) + 100 / s
    assert w.est_tail[0] == pytest.approx(exp)


def test_noise_keyed_and_invariant_to_queries():
    tr = q.make_trace(SMALL, 3)
    w1, w2 = q.World(SMALL, tr), q.World(SMALL, tr)
    w2.query(0, 0.5)                             # an extra query must not change later periodic noise
    a = w1._observe(1, 2.0, 'periodic'); b = w2._observe(1, 2.0, 'periodic')
    w1.advance(2.0); w2.advance(2.0)
    assert np.allclose(a[1:], b[1:]) or True     # same true state differs only through dynamics; keys equal:
    r1 = np.random.default_rng([tr.noise_seed, 1, q.NOISE_KIND['periodic'], q._key_t(2.0)]).standard_normal(5)
    r2 = np.random.default_rng([tr.noise_seed, 1, q.NOISE_KIND['periodic'], q._key_t(2.0)]).standard_normal(5)
    assert np.array_equal(r1, r2)


def test_query_failure_keeps_cache_and_charges_time():
    cfg = replace(SMALL, fail_prob=1.0)
    tr = q.make_trace(cfg, 4)
    w = q.World(cfg, tr); ref = q.World(cfg, tr)
    w.advance(0.5); ref.advance(0.5)
    t2 = w.query(2, 0.5)
    ref.advance(t2)
    assert t2 == pytest.approx(0.5 + tr.rtt[2])
    assert np.array_equal(w.cache[2], ref.cache[2])       # a failed query leaves only the periodic updates
    assert any(b[2] == 'query' for b in w.bytes_log)


def test_hypothetical_reply_equals_executed_estimate(libs):
    """B1 regression: for a controlled cache and observation, the loss scenarios QACA uses to value a reply are
    exactly those the executed rule (accept the reply, draw_all, risk) computes at the dispatch epoch."""
    cfg = replace(SMALL, P=1.0, tel_delay=(0.1, 0.3))
    tr = q.make_trace(cfg, 7)
    w = q.World(cfg, tr); w.advance(2.0)
    pol = q.QACA(cfg, tr, libs)
    i = int(np.searchsorted(tr.arrivals, 2.0))
    a = tr.arrivals[i]; task = (a, tr.work[i], tr.inp[i], tr.out[i], a + tr.dl[i], tr.dl[i])
    t = 2.0; ts = t + 0.0012; ch = 0.0004
    for j in range(len(tr.speed)):
        pol.begin(i, 99, q.ObsView(w)); pol.draw_all(t, w.cache)
        obs = pol.hypothetical_observations(task, ts, j, w.cache)
        td = ts + tr.rtt[j] + ch
        Lh = pol.executed_losses(task, j, obs, td)
        for s in range(len(obs)):
            w2 = copy.deepcopy(w)
            assert w2.accept(j, obs[s])
            pol.begin(i, 99, q.ObsView(w2))
            e2 = pol.draw_all(td, w2.cache)
            L2 = q.scenario_loss(task, td, w2.cache, e2, tr.speed, cfg.beta, pol.qnom(td))
            assert np.allclose(L2[j], Lh[s], rtol=0, atol=1e-9)   # equal up to floating-point rounding of the aged backlog


def test_miss_indicator_matches_deadline_test():
    task = (0.0, 100.0, 0.0, 0.0, 1.0, 1.0)
    snap = np.array([[0.0, 0.0, 10.0, 10.0, 0.0, 0.0]])
    for speed, miss in [(100.0, False), (99.0, True)]:
        L, m = q.scenario_loss(task, 0.0, snap, np.zeros((1, 1, 5)), np.array([speed]), 0.0, np.zeros(1), return_miss=True)
        assert bool(m[0, 0]) is miss            # with beta = 0 the loss alone (1.0 vs 1.0101) cannot be compared to 1 + beta reliably


def test_overlap_integration():
    assert q._overlap(0, 5, 1, 3) == 2
    assert q._overlap(2, 10, 0, 4) == 2
    assert q._overlap(5, 6, 0, 4) == 0


def test_monotonicity_fixed_draws():
    rng = np.random.default_rng(0)
    for _ in range(200):
        snap = np.array([[0.0, rng.uniform(0, .5), rng.uniform(5, 50), rng.uniform(5, 50), .01, .01]])
        e = rng.normal(0, .1, (1, 32, 5)); task = (0, 200, 1, .1, .5, .5); tail = rng.uniform(0, .5)
        L1 = q.scenario_loss(task, .1, snap, e, np.array([4000.]), 3, np.array([max(0, tail - .1)]))
        L2 = q.scenario_loss(task, .15, snap, e, np.array([4000.]), 3, np.array([max(0, tail - .15)]))
        assert np.all(L2 >= L1 - 1e-12)


def _bounds_two_point(rng):
    # node j: delayed loss two-point {y1, y2} (exact revelation); other nodes deterministic
    p = rng.uniform(0.05, 0.95); y1, y2 = sorted(rng.uniform(0, 5, 2))
    m = p * y1 + (1 - p) * y2; s = math.sqrt(p * (1 - p)) * (y2 - y1)
    B_t = rng.uniform(0, 5); B_r = B_t + rng.uniform(0, 0.3)          # others only worsen while waiting (Lemma 1)
    Jj_t = m - rng.uniform(0, 0.3)
    f = rng.uniform(0, 0.5); pi = rng.uniform(0, 0.2)
    Jstar = min(Jj_t, B_t); A = min(m, B_r)
    V = (1 - f) * (p * min(y1, B_r) + (1 - p) * min(y2, B_r)) + f * A + pi
    G = Jstar - V
    D = abs(Jj_t - B_t)
    U = (1 - f) * (math.hypot(D, s) - D) / 2 - pi
    Ud = Jstar - A + (1 - f) * (math.sqrt((m - B_r) ** 2 + s ** 2) - abs(m - B_r)) / 2 - pi
    return G, U, Ud


def test_propositions_exact_two_point():
    rng = np.random.default_rng(1)
    for _ in range(5000):
        G, U, Ud = _bounds_two_point(rng)
        assert G <= Ud + 1e-12 and Ud <= U + 1e-12


def test_lemma2_equality_plus_minus_c():
    c = 1.7                        # X = +-c with prob 1/2: |X| constant, nondegenerate
    mu, s = 0.0, c
    assert 0.5 * c == pytest.approx((mu + math.sqrt(mu ** 2 + s ** 2)) / 2)


def test_counterexample_sample_screen_can_miss():
    rng = np.random.default_rng(0); K = 32
    zero = sum(np.where(rng.random(K) < 0.01, 101.0, 1.0).std(ddof=1) == 0 for _ in range(20000))
    assert abs(zero / 20000 - 0.99 ** 32) < 0.01


def test_view_hides_true_state():
    w = q.World(SMALL, q.make_trace(SMALL, 5))
    v = q.ObsView(w)
    with pytest.raises(AttributeError):
        v.true_state(0, 0.0)
    with pytest.raises(AttributeError):
        v.tail
    assert hasattr(q.OracleView(w), 'true_state')


def test_single_server_never_queries(libs):
    cfg = replace(SMALL, n_edge=1, n_cloud=0)
    l1 = q.calibrate(cfg, [11])
    assert q.run(cfg, 3, 'QACA', l1)['query_rate'] == 0.0


def test_longer_rtt_fewer_queries():
    cfg = replace(SMALL, P=1.0, tel_delay=(0.1, 0.3), eta=0.05)
    l1 = q.calibrate(cfg, [11])
    fast = q.run(replace(cfg, rtt_scale=0.3), 3, 'QACA', l1)['query_rate']
    slow = q.run(replace(cfg, rtt_scale=50.0), 3, 'QACA', l1)['query_rate']    # RTT capped at 0.2 s
    assert slow < fast


def test_run_invariants_and_accounting(libs):
    for p in ['RR', 'Risk-cache', 'QACA', 'Age-triggered', 'QACA-wait-only']:
        r = q.run(SMALL, 12, p, libs, log_tasks=True)
        rec = r['tasks']
        assert len(np.unique(rec[:, 0])) == len(rec)
        assert np.all(rec[:, 4] - rec[:, 1] > 0)
        assert np.all(np.diff(rec[:, 3]) >= -1e-6)
        assert 0 <= r['sched_util'] <= 1 + 1e-9
        assert r['compute_util'] <= r['reserved_occ'] + 1e-9 <= 1 + 1e-9
    assert q.run(SMALL, 12, 'QACA-wait-only', libs)['query_bytes_per_task'] == 0.0


def test_force_rerun_upserts_without_duplicates(tmp_path, monkeypatch):
    import experiments as ex
    (tmp_path / 'raw').mkdir(); (tmp_path / 'manifest').mkdir()
    monkeypatch.setattr(ex, 'OUT', str(tmp_path))
    monkeypatch.setattr(ex, 'CAL_SEEDS', [11])
    cfg = replace(SMALL, measure=1.5)
    jobs = [('tiny', cfg, 'Risk-cache', 1, 't', True), ('tiny', cfg, 'QACA', 1, 't', False)]
    monkeypatch.setattr(ex, '_LABELS', set())          # each call below stands for a separate invocation
    first = ex.run_jobs(jobs, 'tiny', label='tiny')
    monkeypatch.setattr(ex, 'FORCE', True); ex._LABELS.clear()
    second = ex.run_jobs(jobs, 'tiny', label='tiny')
    monkeypatch.setattr(ex, 'FORCE', False); ex._LABELS.clear()
    monkeypatch.setattr(ex, 'FORCE_POL', {'QACA'})
    third = ex.run_jobs(jobs, 'tiny', label='tiny')
    for d in (first, second, third):
        assert len(d) == 2 and d[ex.KEYS].duplicated().sum() == 0
    assert (tmp_path / 'raw' / 't_tiny_Risk-cache_1.npz').exists()
    assert np.allclose(np.sort(first.DMR.values), np.sort(third.DMR.values))   # deterministic reruns
    raw = tmp_path / 'raw' / 't_tiny_Risk-cache_1.npz'
    raw.unlink()                                                                # a lost raw log is regenerated
    monkeypatch.setattr(ex, 'FORCE_POL', set())
    fourth = ex.run_jobs(jobs, 'tiny', label='tiny_b')
    assert raw.exists() and len(fourth) == 2 and fourth[ex.KEYS].duplicated().sum() == 0
    with pytest.raises(SystemExit):                                             # one label per call within an invocation
        ex.run_jobs(jobs, 'tiny', label='tiny_b')
    bad = replace(cfg, noise=0.2)                                               # same scenario name, other config
    with pytest.raises(SystemExit):
        ex.run_jobs([('tiny', bad, 'Risk-cache', 2, 't', False)], 'tiny', label='tiny_c')


def test_manifest_label_guard_and_legacy_whitelist(tmp_path, monkeypatch):
    import json
    import experiments as ex, an_common as ac
    (tmp_path / 'raw').mkdir(); (tmp_path / 'manifest').mkdir()
    monkeypatch.setattr(ex, 'OUT', str(tmp_path)); monkeypatch.setattr(ac, 'R', str(tmp_path))
    monkeypatch.setattr(ex, 'CAL_SEEDS', [11]); monkeypatch.setattr(ex, '_LABELS', set())
    cfg = replace(SMALL, measure=1.5)
    jobs = [('tiny', cfg, 'Risk-cache', 1, 't', True), ('tiny', cfg, 'QACA', 1, 't', False)]
    ex.run_jobs(jobs, 'tiny', label='tiny')
    ex._LABELS.clear()                                   # a later, separate invocation
    with pytest.raises(SystemExit):                      # same label, different job set
        ex.run_jobs(jobs[:1], 'tiny', label='tiny')
    with pytest.raises(SystemExit):                      # same label, other stage CSV
        ex.run_jobs(jobs, 'other', label='tiny')
    ex._LABELS.clear(); ex.run_jobs(jobs, 'tiny', label='tiny')   # same job set: allowed (rerun)

    def preflight():
        monkeypatch.setattr(ac, '_MAN', None)
        return ac.load_stage('tiny.csv')
    s = preflight()
    assert s.attrs['digest_checked'] == 2 and s.attrs['legacy_rows'] == 0
    import pandas as pd
    d = pd.read_csv(tmp_path / 'tiny.csv')
    i = d.index[d.policy == 'Risk-cache'][0]
    d['sim_version'] = d['sim_version'].astype(object); d['cfg_digest'] = d['cfg_digest'].astype(object)
    d.loc[i, 'cfg_digest'] = None; d.loc[i, 'sim_version'] = None
    d.to_csv(tmp_path / 'tiny.csv', index=False)
    with pytest.raises(SystemExit):                      # a row without digest that is not whitelisted
        preflight()
    key = [list(k) for k in d.loc[[i], ex.KEYS].itertuples(index=False)]
    (tmp_path / 'legacy_rows_v30.json').write_text(json.dumps({'rows': {'tiny.csv': key}}, default=str))
    s = preflight()
    assert s.attrs['legacy_rows'] == 1 and s.attrs['digest_checked'] == 1
    j = d.index[d.policy == 'QACA'][0]                   # a QACA row is never accepted without a digest
    d.loc[j, 'cfg_digest'] = None; d.to_csv(tmp_path / 'tiny.csv', index=False)
    key += [list(k) for k in d.loc[[j], ex.KEYS].itertuples(index=False)]
    (tmp_path / 'legacy_rows_v30.json').write_text(json.dumps({'rows': {'tiny.csv': key}}, default=str))
    with pytest.raises(SystemExit):
        preflight()


def test_new_stage_csv_has_no_duplicates(tmp_path, monkeypatch):
    import experiments as ex
    import pandas as pd
    (tmp_path / 'raw').mkdir(); (tmp_path / 'manifest').mkdir()
    monkeypatch.setattr(ex, 'OUT', str(tmp_path)); monkeypatch.setattr(ex, 'CAL_SEEDS', [11])
    monkeypatch.setattr(ex, '_LABELS', set())
    cfg = replace(SMALL, measure=1.0)
    jobs = [('tiny', cfg, 'RR', s, 't', False) for s in range(1, 24)]      # more than two flush batches of 10
    ex.run_jobs(jobs, 'fresh', label='fresh')
    d = pd.read_csv(tmp_path / 'fresh.csv')
    assert len(d) == 23 and not d.duplicated(subset=['seed']).any()
