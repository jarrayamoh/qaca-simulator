"""QACA reference simulator, version 3.1 (manuscript v6).

Serial central dispatcher, reservation-order execution on M nodes, periodic or push-on-change
telemetry with delay and keyed measurement noise, hidden bursty background load, piecewise-
constant network state. Policies see the world only through an observation view (cache,
own-dispatch bookkeeping, forecasts); Oracle-state alone receives the true state.

Units: seconds, MI, MIPS, MB, MB/s, bytes.
"""
from __future__ import annotations
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'                          # enforced (not setdefault): one BLAS thread in every run
import heapq, math, time, json
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import chi2

SIM_VERSION = '3.1'
RATE_FLOOR = 0.5                                  # MB/s
AGE_EDGES = np.array([0.05, 0.2, 1.0])            # -> 4 age bins (s)
Q_EDGES = np.array([0.005, 0.03, 0.1, 0.3])       # -> 5 backlog bins (s)
MIN_SUPPORT = 30
MISS_TOL = 1e-12                                  # a task finishing at D + 1e-12 s or earlier is not a miss
NOISE_KIND = {'periodic': 1, 'query': 2, 'calib': 3, 'fail': 4, 'init': 5}


@dataclass
class Config:
    n_edge: int = 8
    n_cloud: int = 2
    rho: float = 0.45
    bursty: bool = True
    bg_util: float = 0.10
    bg_mean_service: float = 0.03
    net_change_mean: float = 2.0
    P: float = 0.2
    tel_delay: tuple = (0.01, 0.10)
    noise: float = 0.05
    report_bytes: int = 128
    query_bytes: tuple = (256, 1024)
    rtt_scale: float = 1.0
    fail_prob: float = 0.0
    decision_delay: float = 0.0005
    warmup: float = 10.0
    measure: float = 30.0
    horizon_ext: float = 300.0        # exogenous processes continue this long after arrivals stop
    deadline_tight: tuple = (2.5, 6.0)
    beta: float = 3.0
    K: int = 32
    S: int = 8
    K_post: int = 32                 # unused since v3.1: posterior samples per observation equal K (common uniforms)
    kappa: float = 0.05
    eta: float = 0.01
    m_ref: float = 512.0
    sd_alpha: float = 0.05
    age_threshold: float = 0.4
    random_p: float = 0.1
    queue_aware: bool = True
    delay_model: str = 'fixed'        # 'fixed' or 'measured'
    dispatch_overhead: float = 0.0001
    push_delta: float = 0.0
    push_tick: float = 0.05
    gap_threshold: float = 0.2
    kf_q: float = 1e-4                # Kalman process noise (s^2 per report)
    kf_r: float = 1e-3                # Kalman measurement noise (s^2)
    ewm_w: float = 0.3


@dataclass
class Trace:
    speed: np.ndarray; tier: np.ndarray; base_prop: np.ndarray
    rtt: np.ndarray; qbytes: np.ndarray; tel_delay: np.ndarray; tel_phase: np.ndarray
    arrivals: np.ndarray; work: np.ndarray; inp: np.ndarray; out: np.ndarray; dl: np.ndarray
    bg: list; net: list; noise_seed: int


def _mmpp(rng, rate, horizon, bursty, hi=1.6, lo=0.4, sojourn=1.0):
    t, out = 0.0, []
    state = rng.integers(2)
    while t < horizon:
        dur = rng.exponential(sojourn)
        r = rate * (hi if state else lo) if bursty else rate
        if r > 0:
            n = rng.poisson(r * min(dur, horizon - t))
            out.append(np.sort(rng.uniform(t, min(t + dur, horizon), n)))
        t += dur
        state = 1 - state
    return np.concatenate(out) if out else np.zeros(0)


def make_trace(cfg: Config, seed: int) -> Trace:
    ss = np.random.SeedSequence(seed)
    r_topo, r_task, r_bg, r_net, r_noise = [np.random.default_rng(s) for s in ss.spawn(5)]
    M = cfg.n_edge + cfg.n_cloud
    tier = np.array([0] * cfg.n_edge + [1] * cfg.n_cloud)
    speed = np.where(tier == 0, r_topo.uniform(2000, 8000, M), r_topo.uniform(12000, 24000, M))
    base_prop = np.where(tier == 0, r_topo.uniform(0.002, 0.015, M), r_topo.uniform(0.03, 0.08, M))
    rtt = np.minimum(0.2, (2 * base_prop + 0.002) * cfg.rtt_scale)
    qbytes = r_topo.integers(cfg.query_bytes[0], cfg.query_bytes[1] + 1, M)
    tel_delay = r_topo.uniform(*cfg.tel_delay, M)
    tel_phase = r_topo.uniform(0, cfg.P, M)
    horizon = cfg.warmup + cfg.measure
    lam = cfg.rho * speed.sum() / 275.0
    arr = _mmpp(r_task, lam, horizon, cfg.bursty)
    n = len(arr)
    work = r_task.uniform(50, 500, n); inp = r_task.uniform(0.05, 2.0, n); out = r_task.uniform(0.01, 0.2, n)
    up_nom = np.where(tier == 0, 55.0, 22.5)
    best = np.min(base_prop[None, :] * 2 + inp[:, None] / up_nom + work[:, None] / speed + out[:, None] / up_nom, axis=1)
    dl = np.clip(r_task.uniform(*cfg.deadline_tight, n) * best, 0.15, 1.0)
    ext = horizon + cfg.horizon_ext
    bg = []
    for j in range(M):
        t = _mmpp(r_bg, cfg.bg_util / cfg.bg_mean_service, ext, True, hi=2.0, lo=0.0, sojourn=0.5)
        bg.append(np.stack([t, r_bg.exponential(cfg.bg_mean_service, len(t)) * speed[j]], 1))
    net = []
    for j in range(M):
        ts = [0.0]
        while ts[-1] < ext:
            ts.append(ts[-1] + r_net.exponential(cfg.net_change_mean))
        k = len(ts)
        if tier[j] == 0:
            up = r_net.uniform(10, 100, k); dn = r_net.uniform(10, 100, k)
        else:
            up = r_net.uniform(5, 40, k); dn = r_net.uniform(5, 40, k)
        lu = base_prop[j] * r_net.uniform(0.7, 1.6, k); ld = base_prop[j] * r_net.uniform(0.7, 1.6, k)
        net.append(np.stack([ts, up, dn, lu, ld], 1))
    return Trace(speed, tier, base_prop, rtt, qbytes, tel_delay, tel_phase, arr, work, inp, out, dl, bg, net,
                 int(r_noise.integers(2**31)))


def _key_t(t):
    """Timestamp component of the noise key, at a resolution of one microsecond."""
    return int(round(t * 1e6))


class World:
    """Ground truth, telemetry and the dispatcher's own bookkeeping."""

    def __init__(self, cfg: Config, tr: Trace):
        self.cfg, self.tr = cfg, tr
        M = self.M = len(tr.speed)
        self.tail = np.zeros(M)
        self.net_idx = np.zeros(M, dtype=int)
        self.now = 0.0
        self.heap = []; self.seq = 0
        for j in range(M):
            if len(tr.bg[j]):
                self._push(tr.bg[j][0, 0], 'bg', j, 0)
            if len(tr.net[j]) > 1:
                self._push(tr.net[j][1, 0], 'net', j, 1)
            self._push(tr.tel_phase[j], 'sample', j, None)
        self.cache = np.zeros((M, 6)); self.prev = np.full((M, 6), np.nan)
        self.est_tail = np.zeros(M)
        self.own = [[] for _ in range(M)]
        self.fc_err = np.zeros(M)                       # EWM forecast-error estimate
        self.kf_x = np.zeros(M); self.kf_P = np.full(M, 1e-2)   # Kalman bias estimate
        self.last_sent_b = np.zeros(M); self.last_sent_t = np.zeros(M)
        self.bytes_log = []                             # (time, bytes, kind, task_id)
        self.res_log = [[] for _ in range(M)]           # (reservation time, start, finish)
        self.cur_task = -1
        self.q_count = 0
        for j in range(M):
            self.cache[j] = self._observe(j, 0.0, 'init')
            self.est_tail[j] = self.cache[j, 1]

    # ------------------------------------------------------------------ events
    def _push(self, t, kind, j, p):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, kind, j, p))

    def net_state(self, j):
        return self.tr.net[j][self.net_idx[j], 1:]

    def true_state(self, j, t):
        up, dn, lu, ld = self.net_state(j)
        return np.array([t, max(0.0, self.tail[j] - t), up, dn, lu, ld])

    def _observe(self, j, t, kind):
        s = self.true_state(j, t)
        nz = self.cfg.noise
        if nz > 0:
            rng = np.random.default_rng([self.tr.noise_seed, j, NOISE_KIND[kind], _key_t(t)])
            s[1:] = s[1:] * (1 + nz * rng.standard_normal(5))
        s[1] = max(0.0, s[1]); s[2] = max(RATE_FLOOR, s[2]); s[3] = max(RATE_FLOOR, s[3])
        s[4] = max(0.0, s[4]); s[5] = max(0.0, s[5])
        return s

    def _replay(self, j, snap, upto):
        T = snap[0] + snap[1]
        for (tk, ready, dur) in self.own[j]:          # chronological; at or after the sampling time (samples precede dispatches)
            if tk >= snap[0] and tk <= upto:
                T = max(ready, T) + dur
        return T

    def accept(self, j, snap):
        if snap[0] < self.cache[j, 0]:
            return False
        tau = snap[0]
        pred = max(0.0, self._replay(j, self.cache[j], tau) - tau)
        err = snap[1] - pred
        w = self.cfg.ewm_w
        self.fc_err[j] = (1 - w) * self.fc_err[j] + w * err
        P = self.kf_P[j] + self.cfg.kf_q
        Kg = P / (P + self.cfg.kf_r)
        self.kf_x[j] = self.kf_x[j] + Kg * (err - self.kf_x[j]); self.kf_P[j] = (1 - Kg) * P
        self.prev[j] = self.cache[j]; self.cache[j] = snap
        self.own[j] = [x for x in self.own[j] if x[0] >= tau]
        self.est_tail[j] = self._replay(j, snap, np.inf)
        return True

    def qhat(self, t):
        return np.maximum(0.0, self.est_tail - t)

    def _reserve(self, j, t, start, finish):
        self.res_log[j].append((t, start, finish))

    def advance(self, t):
        tr, cfg = self.tr, self.cfg
        while self.heap and self.heap[0][0] <= t:
            et, _, kind, j, p = heapq.heappop(self.heap)
            self.now = et
            if kind == 'bg':
                w = tr.bg[j][p, 1]
                start = max(et, self.tail[j]); fin = start + w / tr.speed[j]
                self._reserve(j, et, start, fin); self.tail[j] = fin
                if p + 1 < len(tr.bg[j]):
                    self._push(tr.bg[j][p + 1, 0], 'bg', j, p + 1)
            elif kind == 'net':
                self.net_idx[j] = p
                if p + 1 < len(tr.net[j]):
                    self._push(tr.net[j][p + 1, 0], 'net', j, p + 1)
            elif kind == 'sample':
                if cfg.push_delta > 0:
                    b = max(0.0, self.tail[j] - et)
                    if abs(b - self.last_sent_b[j]) > cfg.push_delta or et - self.last_sent_t[j] >= cfg.P - 1e-9:
                        snap = self._observe(j, et, 'periodic')
                        self.last_sent_b[j] = b; self.last_sent_t[j] = et
                        self.bytes_log.append((et, cfg.report_bytes, 'periodic', -1))
                        self._push(et + tr.tel_delay[j], 'deliver', j, snap)
                    self._push(et + cfg.push_tick, 'sample', j, None)
                else:
                    snap = self._observe(j, et, 'periodic')
                    self.bytes_log.append((et, cfg.report_bytes, 'periodic', -1))
                    self._push(et + tr.tel_delay[j], 'deliver', j, snap)
                    self._push(et + cfg.P, 'sample', j, None)
            elif kind == 'deliver':
                self.accept(j, p)
        self.now = t

    def query(self, j, t, instant=False):
        """Synchronous query issued at t; returns the time of the reply (or timeout)."""
        self.q_count += 1
        r = 0.0 if instant else self.tr.rtt[j]
        self.bytes_log.append((t, int(self.tr.qbytes[j]), 'query', self.cur_task))
        self.advance(t + r / 2)
        snap = self._observe(j, t + r / 2, 'query')
        self.advance(t + r)
        u = np.random.default_rng([self.tr.noise_seed, j, NOISE_KIND['fail'], _key_t(t)]).random()
        if u >= self.cfg.fail_prob:
            self.accept(j, snap)
        return t + r

    def dispatch(self, j, t, w, b, o):
        c = self.cache[j]
        ready = t + c[4] + b / c[2]
        dur = w / self.tr.speed[j]
        self.own[j].append((t, ready, dur))
        self.est_tail[j] = max(ready, self.est_tail[j]) + dur
        up, dn, lu, ld = self.net_state(j)
        start = max(t + lu + b / up, self.tail[j])
        finish = start + w / self.tr.speed[j]
        self._reserve(j, t, start, finish)
        self.tail[j] = finish
        return finish + ld + o / dn

    def true_completions(self, t, w, b, o):
        """Counterfactual true completion time on every node if dispatched at t (offline diagnostics only)."""
        out = np.empty(self.M)
        for j in range(self.M):
            up, dn, lu, ld = self.net_state(j)
            out[j] = max(t + lu + b / up, self.tail[j]) + w / self.tr.speed[j] + ld + o / dn
        return out


class ObsView:
    """What a policy may see: cache, own-dispatch bookkeeping and forecasts. No true state."""
    __slots__ = ('_w',)

    def __init__(self, world):
        object.__setattr__(self, '_w', world)

    @property
    def cache(self): return self._w.cache

    @property
    def prev(self): return self._w.prev

    @property
    def est_tail(self): return self._w.est_tail

    @property
    def fc_err(self): return self._w.fc_err

    @property
    def kf_x(self): return self._w.kf_x

    def qhat(self, t): return self._w.qhat(t)


class OracleView(ObsView):
    __slots__ = ()

    def true_state(self, j, t): return self._w.true_state(j, t)


# ----------------------------------------------------------------------------
# residual libraries
# ----------------------------------------------------------------------------
def age_bin(a):
    return np.searchsorted(AGE_EDGES, a, side='right')


def q_bin(q):
    return np.searchsorted(Q_EDGES, q, side='right')


class Library:
    """Prior residuals [backlog, up, down, lu, ld] by tier x age bin x backlog bin (fallback tier/age, tier),
    plus a separate fresh-observation pool by tier x backlog bin (fallback tier) used only for posteriors."""

    def __init__(self, rows, fresh_rows=None):
        rows = np.asarray(rows)
        tier = rows[:, 0].astype(int); ab = age_bin(rows[:, 1]); qb = q_bin(rows[:, 2]); res = rows[:, 3:]
        self.full, self.ta, self.t, self.counts = {}, {}, {}, {}
        for tt in (0, 1):
            m = tier == tt
            self.t[tt] = res[m] if m.sum() else np.zeros((1, 5))
            for a in range(len(AGE_EDGES) + 1):
                ma = m & (ab == a)
                if ma.sum() >= MIN_SUPPORT:
                    self.ta[(tt, a)] = res[ma]
                for qq in range(len(Q_EDGES) + 1):
                    mq = ma & (qb == qq)
                    self.counts[(tt, a, qq)] = int(mq.sum())
                    if mq.sum() >= MIN_SUPPORT:
                        self.full[(tt, a, qq)] = res[mq]
        self.fresh, self.fresh_t, self.fresh_counts = {}, {}, {}
        if fresh_rows is not None and len(fresh_rows):
            fr = np.asarray(fresh_rows); ft = fr[:, 0].astype(int); fq = q_bin(fr[:, 2]); fres = fr[:, 3:]
            for tt in (0, 1):
                m = ft == tt
                self.fresh_t[tt] = fres[m] if m.sum() else np.zeros((1, 5))
                for qq in range(len(Q_EDGES) + 1):
                    mq = m & (fq == qq)
                    self.fresh_counts[(tt, qq)] = int(mq.sum())
                    if mq.sum() >= MIN_SUPPORT:
                        self.fresh[(tt, qq)] = fres[mq]
        self.draws = 0; self.fallbacks = 0; self.fdraws = 0; self.ffallbacks = 0

    def pool(self, tier, age, q):
        a, qq = int(age_bin(age)), int(q_bin(q))
        self.draws += 1
        arr = self.full.get((tier, a, qq))
        if arr is None:
            self.fallbacks += 1
            arr = self.ta.get((tier, a))
            if arr is None:
                arr = self.t[tier]
        return arr

    def draw(self, tier, age, q, size, rng):
        arr = self.pool(tier, age, q)
        return arr[rng.integers(len(arr), size=size)]

    def draw_fresh(self, tier, q, size, rng):
        self.fdraws += 1
        arr = self.fresh.get((tier, int(q_bin(q))))
        if arr is None:
            self.ffallbacks += 1
            arr = self.fresh_t.get(tier, np.zeros((1, 5)))
        return arr[rng.integers(len(arr), size=size)]


# ----------------------------------------------------------------------------
# loss evaluation
# ----------------------------------------------------------------------------
def scenario_loss(task, t, snap, e, speed, beta, qnom, return_miss=False):
    a, w, b, o, D, d = task
    t = np.asarray(t, dtype=float)
    tt = t[..., None] if t.ndim else t
    tail = tt + np.maximum(0.0, qnom[..., None] + e[..., 0])
    up = np.maximum(RATE_FLOOR, snap[..., 2, None] + e[..., 1])
    dn = np.maximum(RATE_FLOOR, snap[..., 3, None] + e[..., 2])
    lu = np.maximum(0.0, snap[..., 4, None] + e[..., 3])
    ld = np.maximum(0.0, snap[..., 5, None] + e[..., 4])
    c = np.maximum(tt + lu + b / up, tail) + w / speed[..., None] + ld + o / dn
    miss = c > D + MISS_TOL
    L = (c - a) / d + beta * miss
    return (L, miss) if return_miss else L


def nominal_completion(task, t, snap, speed, qnom):
    a, w, b, o, D, d = task
    return np.maximum(t + snap[:, 4] + b / snap[:, 2], t + qnom) + w / speed + snap[:, 5] + o / snap[:, 3]


# ----------------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------------
class Policy:
    name = 'base'
    forecast = None          # None, 'ewm' or 'kf'

    def __init__(self, cfg, tr, libs=None):
        self.cfg, self.tr, self.libs = cfg, tr, libs or {}
        self.M = len(tr.speed)
        self.wait_inv_d = 0.0
        self.cost = None

    @property
    def lib(self):
        return self.libs.get({'ewm': 'ewm', 'kf': 'kf'}.get(self.forecast, 'base'))

    def begin(self, task_id, seed, view):
        self.seed, self.task_id, self.world = seed, task_id, view
        self.n_lookahead = 0
        self.last_pm = np.nan; self.pm_all = None

    def key(self, j, stage):
        return np.random.default_rng([self.seed, self.task_id, j, stage])

    def plan(self, task, t, view):
        return None

    def offset(self):
        if self.forecast == 'ewm':
            return self.world.fc_err
        if self.forecast == 'kf':
            return self.world.kf_x
        return 0.0

    def qnom(self, t):
        t = np.asarray(t, dtype=float)
        return np.maximum(0.0, self.world.est_tail + self.offset() - (t[..., None] if t.ndim else t))

    def draw_all(self, t, cache):
        """K residual vectors per node. Uniforms are keyed by (seed, task, 0) and indexed by (node, k), and are
        mapped to pool rows by floor(u * pool size), so node j's draws never depend on other nodes' pools and are
        identical on every call for this task (common random numbers)."""
        K = self.cfg.K
        ages = t - cache[:, 0]; qn = self.qnom(t)
        u = np.random.default_rng([self.seed, self.task_id, 0]).random((self.M, K))
        self._U = u                      # kept: QACA evaluates hypothetical replies with the same uniforms
        e = np.empty((self.M, K, 5))
        for j in range(self.M):
            arr = self.lib.pool(int(self.tr.tier[j]), ages[j], qn[j])
            e[j] = arr[(u[j] * len(arr)).astype(int)]
        return e

    def risk(self, task, t, cache, e):
        L, miss = scenario_loss(task, t, cache, e, self.tr.speed, self.cfg.beta, self.qnom(t), return_miss=True)
        self._lastL = L; self._lastMiss = miss
        return L.mean(1), L

    def pick(self, J):
        j = int(np.argmin(J))
        pm = self._lastMiss.mean(1)              # miss indicator of the modeled deadline test, not inferred from the loss
        self.last_pm = float(pm[j]); self.pm_all = pm
        return j


class RR(Policy):
    name = 'RR'

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.k = 0

    def choose(self, task, t, view):
        j = self.k % self.M; self.k += 1
        return j


class MCT(Policy):
    name = 'MCT-cache'

    def choose(self, task, t, view):
        return int(np.argmin(nominal_completion(task, t, view.cache, self.tr.speed, view.qhat(t))))


class Oracle(Policy):
    name = 'Oracle-state'

    def choose(self, task, t, view):
        true = np.array([view.true_state(j, t) for j in range(self.M)])
        return int(np.argmin(nominal_completion(task, t, true, self.tr.speed, true[:, 1])))


class RiskCache(Policy):
    name = 'Risk-cache'

    def plan(self, task, t, view):
        return None

    def choose(self, task, t, view):
        e = self.draw_all(t, view.cache)
        J, _ = self.risk(task, t, view.cache, e)
        return self.pick(J)


class PredEWM(RiskCache):
    name = 'Prediction-EWM'; forecast = 'ewm'


class PredKalman(RiskCache):
    name = 'Prediction-Kalman'; forecast = 'kf'


class QueryPolicy(RiskCache):
    def plan(self, task, t, view):
        e = self.draw_all(t, view.cache)
        J, _ = self.risk(task, t, view.cache, e)
        return self.target(task, t, view, J)


class GapQuery(QueryPolicy):
    name = 'Gap-query'

    def target(self, task, t, view, J):
        o = np.argsort(J, kind='stable')[:2]
        L = self._lastL
        j = int(o[0]) if L[o[0]].std() >= L[o[1]].std() else int(o[1])
        ext = self.wait_inv_d * self.tr.rtt[j] if self.cfg.queue_aware else 0.0
        return j if (J[o[1]] - J[o[0]]) + ext < self.cfg.gap_threshold else None


class AlwaysRefresh(QueryPolicy):
    name = 'Always-refresh'

    def target(self, task, t, view, J):
        return int(np.argmin(J))


class AgeTriggered(QueryPolicy):
    name = 'Age-triggered'

    def target(self, task, t, view, J):
        j = int(np.argmin(J))
        return j if t - view.cache[j, 0] > self.cfg.age_threshold else None


class RandomQuery(QueryPolicy):
    name = 'Random-query'

    def target(self, task, t, view, J):
        u = self.key(0, 7).random(2)
        return int(u[1] * self.M) if u[0] < self.cfg.random_p else None


class QACA(RiskCache):
    name = 'QACA'
    screening = True
    top_b = 0
    bound = 'U'              # 'U' (Proposition 1) or 'Ud' (Proposition 2, plug-in)
    wait_only = False        # control: wait r_j instead of querying
    instant = False          # control: observation delivered without delay

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.bound_log = []; self.task_log = None

    def plan(self, task, t, view):
        cfg, tr, M = self.cfg, self.tr, self.M
        cache = view.cache
        e = self.draw_all(t, cache)
        J0, _ = self.risk(task, t, cache, e)
        info = {'screened': 0, 'max_U': np.nan, 'max_G': np.nan, 'max_ratio': np.nan}
        self.task_log = info
        if M < 2:                                        # no alternative: a query cannot change the placement
            info['screened'] = M
            return None
        order = np.argsort(J0, kind='stable')
        f = cfg.fail_prob
        W = self.wait_inv_d if cfg.queue_aware else 0.0
        price = cfg.kappa * tr.qbytes / cfg.m_ref + W * tr.rtt
        others0 = np.where(np.arange(M) == order[0], J0[order[1]], J0[order[0]])
        gap = np.abs(J0 - others0)
        tq = t + tr.rtt
        Lself = scenario_loss(task, tq, cache, e, tr.speed, cfg.beta, np.maximum(0.0, view.est_tail + self.offset() - tq))
        sd_raw = Lself.std(1, ddof=1)
        sd = sd_raw * math.sqrt((cfg.K - 1) / chi2.ppf(cfg.sd_alpha, cfg.K - 1))
        U = (1 - f) * (np.hypot(gap, sd) - gap) / 2 - price
        if self.bound == 'Ud' or getattr(self, 'audit_ud', False):
            # plug-in Proposition 2: needs every node at t + r_j (one vectorized call)
            T = tq[:, None]
            Lr = scenario_loss(task, T, cache, e, tr.speed, cfg.beta, np.maximum(0.0, view.est_tail[None, :] + self.offset() - T))
            Jr = Lr.mean(2)
            m = Jr[np.arange(M), np.arange(M)]
            Jr_o = Jr.copy(); Jr_o[np.arange(M), np.arange(M)] = np.inf
            B = Jr_o.min(1); A = np.minimum(m, B)
            Ud = J0.min() - A + (1 - f) * (np.sqrt((m - B) ** 2 + sd ** 2) - np.abs(m - B)) / 2 - price
            Ud_raw = J0.min() - A + (1 - f) * (np.sqrt((m - B) ** 2 + sd_raw ** 2) - np.abs(m - B)) / 2 - price
            self._Ud = (Ud, Ud_raw)
            if self.bound == 'Ud':
                U = Ud
        den = price + cfg.eta
        ratio = np.where(den > 0, (1 - f) * sd / (2 * np.where(den > 0, den, 1)), np.where((1 - f) * sd > 0, np.inf, 0.0))
        info['max_U'] = float(U.max()); info['max_ratio'] = float(ratio.max())
        self.audit = dict(gap=gap, sd_raw=sd_raw, sd=sd, price=price, U=U, Y={}, Jr_self={}, J0=J0, V={}, EVar={},
                          Ud=getattr(self, '_Ud', (None, None))[0], Ud_raw=getattr(self, '_Ud', (None, None))[1])
        if self.top_b:
            cand = np.sort(np.argsort(-sd_raw, kind='stable')[:self.top_b])
        elif self.screening:
            cand = np.flatnonzero(U > cfg.eta)
        else:
            cand = np.arange(M)
        info['screened'] = M - len(cand)
        self.n_lookahead = len(cand)
        if len(cand) == 0:
            return None
        # Three epochs. Planning epoch t (screen, prices and prior draws). Send epoch ts = t + per_cand * |Q|, when a
        # query would leave. Dispatch epochs: t0 = ts + choose without a query, ts + r_j + choose after a reply.
        # The queue proxy in the price and the screen stay frozen at the planning epoch (approximation).
        pc = self.cost['per_cand'] if self.cost is not None else 0.0
        ch = self.cost['choose'] if self.cost is not None else 0.0
        n_ep = getattr(self, 'epoch_n', None)          # audit only: impose another policy's survivor count on the epoch
        ts = t + pc * (len(cand) if n_ep is None else n_ep)
        Jd, _ = self.risk(task, ts + ch, cache, e)
        best = Jd.min()
        self.audit['best'] = best
        T = (ts + tr.rtt[cand] + ch)[:, None]
        Lr = scenario_loss(task, T, cache, e, tr.speed, cfg.beta, np.maximum(0.0, view.est_tail[None, :] + self.offset() - T))
        Jr = Lr.mean(2)
        gains = {}
        for i, j in enumerate(cand):
            j = int(j)
            self.audit['Jr_self'][j] = Jr[i, j]
            V = self.post_query_loss(task, ts, ch, j, cache, Jr[i], price[j])
            self.audit['V'][j] = V
            gains[j] = best - V
            self.bound_log.append((gains[j], U[j]))
        jbest = min(gains, key=lambda k: (-gains[k], k))
        info['max_G'] = gains[jbest]
        return jbest if gains[jbest] > cfg.eta else None

    def hypothetical_observations(self, task, ts, j, cache):
        """S hypothetical replies: node j's latent state at the sampling instant ts + r_j/2, drawn from its prior
        stratum (own key), plus measurement noise. Returns the observed snapshots (S x 6)."""
        cfg, tr = self.cfg, self.tr
        S = cfg.S; r = tr.rtt[j]; tier = int(tr.tier[j])
        tm = ts + r / 2
        snap = cache[j]
        off = self.offset(); off_j = off[j] if np.ndim(off) else off
        q_m = max(0.0, self.world.est_tail[j] + off_j - tm)
        rng = self.key(j, 1)
        em = self.lib.draw(tier, tm - snap[0], q_m, S, rng)
        true = np.empty((S, 6)); true[:, 0] = tm
        true[:, 1] = np.maximum(0.0, q_m + em[:, 0])
        true[:, 2] = np.maximum(RATE_FLOOR, snap[2] + em[:, 1]); true[:, 3] = np.maximum(RATE_FLOOR, snap[3] + em[:, 2])
        true[:, 4] = np.maximum(0.0, snap[4] + em[:, 3]); true[:, 5] = np.maximum(0.0, snap[5] + em[:, 4])
        obs = true.copy()
        if cfg.noise > 0:
            obs[:, 1:] *= 1 + cfg.noise * rng.standard_normal((S, 5))
        obs[:, 1] = np.maximum(0, obs[:, 1]); obs[:, 2:4] = np.maximum(RATE_FLOOR, obs[:, 2:4]); obs[:, 4:] = np.maximum(0, obs[:, 4:])
        return obs

    def executed_losses(self, task, j, obs, td):
        """Scenario losses of node j at the dispatch epoch td that the executed rule (draw_all + risk) would compute
        after accepting each observation in obs: aged stratum for the reply's age on receipt plus the choice time,
        backlog aged the same way, and the task's own uniforms for node j (common uniforms)."""
        tr = self.tr; tier = int(tr.tier[j])
        off = self.offset(); off_j = off[j] if np.ndim(off) else off
        age = td - obs[:, 0]
        qn = np.maximum(0.0, obs[:, 1] + off_j - age)          # est_tail = sample time + observed backlog (no own dispatch since)
        u = self._U[j]
        es = np.empty((len(obs), len(u), 5))
        for s in range(len(obs)):
            arr = self.lib.pool(tier, age[s], qn[s])
            es[s] = arr[(u * len(arr)).astype(int)]
        return scenario_loss(task, td, obs, es, np.full(len(obs), tr.speed[j]), self.cfg.beta, qn)

    def post_query_loss(self, task, ts, ch, j, cache, Jr, price):
        obs = self.hypothetical_observations(task, ts, j, cache)
        Ls = self.executed_losses(task, j, obs, ts + self.tr.rtt[j] + ch)
        Y = Ls.mean(1)
        if hasattr(self, 'audit'):
            self.audit['Y'][j] = Y; self.audit['EVar'][j] = float(Ls.var(1).mean())
        others = np.delete(Jr, j).min()
        f = self.cfg.fail_prob
        return (1 - f) * np.minimum(Y, others).mean() + f * Jr.min() + price


class QACAFull(QACA):
    name = 'QACA-full'; screening = False


class QACATopB(QACA):
    name = 'QACA-topB'; screening = False; top_b = 3


class QACAUd(QACA):
    name = 'QACA-Ud'; bound = 'Ud'


class QACAWait(QACA):
    name = 'QACA-wait-only'; wait_only = True


class QACAInstant(QACA):
    name = 'QACA-instant'; instant = True


class QACAEWM(QACA):
    name = 'QACA+EWM'; forecast = 'ewm'


class QACAKalman(QACA):
    name = 'QACA+Kalman'; forecast = 'kf'


class QACANoUnc(QACA):
    name = 'QACA-no-uncertainty'

    def draw_all(self, t, cache):
        return np.zeros((self.M, 1, 5))

    def plan(self, task, t, view):
        self.task_log = {'screened': self.M, 'max_U': np.nan, 'max_G': np.nan, 'max_ratio': np.nan}
        return None                       # deterministic model: no information value (Corollary 3)


POLICIES = {c.name: c for c in [RR, MCT, RiskCache, PredEWM, PredKalman, AlwaysRefresh, AgeTriggered, RandomQuery,
                                GapQuery, QACA, QACAFull, QACATopB, QACAUd, QACAWait, QACAInstant, QACAEWM, QACAKalman,
                                QACANoUnc, Oracle]}
POLICIES['Prediction-only'] = PredEWM

# ----------------------------------------------------------------------------
# decision-cost model (fitted by measure_costs.py; coefficients linear in M)
# ----------------------------------------------------------------------------
_cm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'cost_model.json')
def _load_cost_model(p):
    with open(p) as f:
        return json.load(f)


COST_MODEL = _load_cost_model(_cm_path) if os.path.exists(_cm_path) else {}


def cost_for(policy_name, M, K=32, S=8):
    """Modeled decision cost: coefficients linear in M fitted at K = 32, S = 8, scaled by the measured K and S ratios
    of the policy (risk-based policies only; others do not depend on K or S)."""
    name = COST_MODEL.get('_alias', {}).get(policy_name, policy_name)
    c = COST_MODEL[name]
    f = 1.0
    risk_based = name not in ('RR', 'MCT-cache', 'Oracle-state', 'QACA-no-uncertainty')
    fam = 'QACA' if name.startswith('QACA') else 'Risk-cache'
    if risk_based and K != 32:
        kr = COST_MODEL.get('_K_ratio', {}).get(fam, {})
        if str(K) not in kr:
            raise KeyError(f'no measured K ratio for {fam} at K = {K}; run measure_k.py')
        f *= kr[str(K)]
    if risk_based and fam == 'QACA' and S != 8:
        sr = COST_MODEL.get('_S_ratio', {}).get('QACA', {})
        if str(S) not in sr:
            raise KeyError(f'no measured S ratio for QACA at S = {S}; run measure_k.py')
        f *= sr[str(S)]
    return {k: f * max(0.0, c[k][0] + c[k][1] * M) for k in ('plan', 'per_cand', 'choose')}


def _overlap(a, b, lo, hi):
    return max(0.0, min(b, hi) - max(a, lo))


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------
def run(cfg: Config, seed: int, policy_name: str, libs=None, collect=None, log_tasks=False, counterfactual=False):
    tr = make_trace(cfg, seed)
    world = World(cfg, tr)
    pol = POLICIES[policy_name](cfg, tr, libs)
    view = OracleView(world) if policy_name == 'Oracle-state' else ObsView(world)
    for L in (libs or {}).values():
        L.draws = L.fallbacks = L.fdraws = L.ffallbacks = 0
    M = len(tr.speed)
    measured_model = cfg.delay_model == 'measured'
    cm = cost_for(policy_name, M, cfg.K, cfg.S) if measured_model else None
    pol.cost = cm
    n = len(tr.arrivals)
    t_lo, t_hi = cfg.warmup, cfg.warmup + cfg.measure
    rec = []; cf = []
    sched_busy = 0.0
    cum_inv_d = np.concatenate([[0.0], np.cumsum(1.0 / tr.dl)])
    sched_free = 0.0
    for i in range(n):
        a = tr.arrivals[i]
        task = (a, tr.work[i], tr.inp[i], tr.out[i], a + tr.dl[i], tr.dl[i])
        start = max(a, sched_free)
        t = start + (cfg.dispatch_overhead + cm['plan'] if measured_model else cfg.decision_delay)
        world.advance(t)
        world.cur_task = i; world.q_count = 0
        if collect is not None:
            collect(world, t)
        pol.begin(i, seed, view)
        hi = int(np.searchsorted(tr.arrivals, t, side='right'))
        pol.wait_inv_d = cum_inv_d[hi] - cum_inv_d[min(i + 1, hi)]
        c0 = time.perf_counter_ns()
        q = pol.plan(task, t, view)
        c1 = time.perf_counter_ns()
        if measured_model:
            t += cm['per_cand'] * getattr(pol, 'n_lookahead', 0)
            world.advance(t)
        qwait = 0.0
        if q is not None:
            if getattr(pol, 'wait_only', False):
                t2 = t + tr.rtt[q]; world.advance(t2)
            else:
                t2 = world.query(q, t, instant=getattr(pol, 'instant', False))
            qwait = t2 - t; t = t2
        if measured_model:
            t += cm['choose']
        world.advance(t)
        c2 = time.perf_counter_ns()
        j = pol.choose(task, t, view)
        c3 = time.perf_counter_ns()
        if counterfactual and pol.pm_all is not None:
            truec = world.true_completions(t, tr.work[i], tr.inp[i], tr.out[i])
            cf.append(np.concatenate([[i, j, q is not None], pol.pm_all, truec > task[4] + MISS_TOL]))
        comp = world.dispatch(j, t, tr.work[i], tr.inp[i], tr.out[i])
        assert world.q_count <= 1, 'more than one query for a task'
        sched_busy += _overlap(start, t, t_lo, t_hi)
        sched_free = t
        measured = t_lo <= a < t_hi
        tl = getattr(pol, 'task_log', None) or {}
        rec.append((i, a, task[4], t, comp, j, comp > task[4] + MISS_TOL, q is not None, start - a, qwait,
                    c1 - c0 + c3 - c2, measured, tl.get('screened', np.nan), tl.get('max_U', np.nan),
                    tl.get('max_G', np.nan), tl.get('max_ratio', np.nan), pol.last_pm, c1 - c0, c3 - c2,
                    getattr(pol, 'n_lookahead', 0)))
        if hasattr(pol, 'task_log'):
            pol.task_log = None
    rec = np.array(rec, dtype=float)
    m = rec[:, 11] == 1; N = int(m.sum())
    rt = rec[m, 4] - rec[m, 1]
    bl = world.bytes_log
    bt = np.array([x[0] for x in bl]); bb = np.array([x[1] for x in bl]); bq = np.array([x[2] == 'query' for x in bl])
    btask = np.array([x[3] for x in bl])
    meas_ids = set(rec[m, 0].astype(int).tolist())
    in_win = (bt >= t_lo) & (bt < t_hi)
    cohort_q = np.array([k in meas_ids for k in btask]) & bq
    # node accounting: computing utilization (overlap of compute intervals) and reserved occupancy (union of
    # [reservation time, finish) intervals), both integrated exactly over the measurement window
    comp_t = 0.0; res_t = 0.0
    for j in range(M):
        iv = []
        for (tres, s0, f0) in world.res_log[j]:
            comp_t += _overlap(s0, f0, t_lo, t_hi)
            iv.append((tres, f0))
        iv.sort(); cur_s, cur_e = None, None
        for s0, f0 in iv:
            if cur_e is None or s0 > cur_e:
                if cur_e is not None:
                    res_t += _overlap(cur_s, cur_e, t_lo, t_hi)
                cur_s, cur_e = s0, f0
            else:
                cur_e = max(cur_e, f0)
        if cur_e is not None:
            res_t += _overlap(cur_s, cur_e, t_lo, t_hi)
    loss = (rec[m, 4] - rec[m, 1]) / tr.dl[rec[m, 0].astype(int)] + cfg.beta * rec[m, 6]
    base = libs.get('base') if libs else None
    res = dict(policy=policy_name, seed=seed, N=N, DMR=float(rec[m, 6].mean()),
               mean_rt=float(rt.mean() * 1000), p95_rt=float(np.quantile(rt, .95) * 1000), p99_rt=float(np.quantile(rt, .99) * 1000),
               bytes_per_task=float(bb[in_win].sum() / N), query_bytes_per_task=float(bb[in_win & bq].sum() / N),
               periodic_bytes_per_task=float(bb[in_win & ~bq].sum() / N), cohort_query_bytes_per_task=float(bb[cohort_q].sum() / N),
               query_rate=float(rec[m, 7].mean()), cpu_mean_ms=float(np.mean(rec[m, 10]) / 1e6),
               cpu_median_ms=float(np.median(rec[m, 10]) / 1e6), queue_wait_ms=float(rec[m, 8].mean() * 1000),
               query_wait_ms=float(rec[m, 9].mean() * 1000), sched_util=float(sched_busy / cfg.measure),
               compute_util=float(comp_t / (M * cfg.measure)), reserved_occ=float(res_t / (M * cfg.measure)),
               mean_loss=float(loss.mean()), screen_rate=float(np.nanmean(rec[m, 12]) / M) if np.isfinite(rec[m, 12]).any() else np.nan,
               lib_fallback=float(base.fallbacks / max(base.draws, 1)) if base is not None else np.nan,
               fresh_fallback=float(base.ffallbacks / max(base.fdraws, 1)) if base is not None and base.fdraws else np.nan,
               last_dispatch=float(rec[:, 3].max()), last_completion=float(rec[:, 4].max()),
               exo_end=float(cfg.warmup + cfg.measure + cfg.horizon_ext))
    if log_tasks:
        res['tasks'] = rec.astype(np.float32)
        res['bounds'] = np.array(getattr(pol, 'bound_log', []), dtype=np.float32)
    if counterfactual:
        res['cf'] = np.array(cf, dtype=np.float32)
    return res


# ----------------------------------------------------------------------------
# calibration: MCT-cache and RR are both run on every calibration seed
# ----------------------------------------------------------------------------
def calibrate(cfg: Config, seeds, every=5):
    rows, rows_ewm, rows_kf, fresh = [], [], [], []
    for s in seeds:
        for pname in ('MCT-cache', 'RR'):
            cnt = [0]

            def collect(world, t):
                cnt[0] += 1
                if cnt[0] % every:
                    return
                cache = world.cache; age = t - cache[:, 0]
                qn = world.qhat(t)
                qe = np.maximum(0.0, world.est_tail + world.fc_err - t)
                qk = np.maximum(0.0, world.est_tail + world.kf_x - t)
                for j in range(world.M):
                    tru = world.true_state(j, t)
                    rn = [tru[2] - cache[j, 2], tru[3] - cache[j, 3], tru[4] - cache[j, 4], tru[5] - cache[j, 5]]
                    tier = world.tr.tier[j]
                    rows.append([tier, age[j], qn[j], tru[1] - qn[j]] + rn)
                    rows_ewm.append([tier, age[j], qe[j], tru[1] - qe[j]] + rn)
                    rows_kf.append([tier, age[j], qk[j], tru[1] - qk[j]] + rn)
                    ob = world._observe(j, t, 'calib')           # fresh observation: measurement noise only
                    fresh.append([tier, 0.0, ob[1], tru[1] - ob[1], tru[2] - ob[2], tru[3] - ob[3], tru[4] - ob[4], tru[5] - ob[5]])
            run(cfg if COST_MODEL else replace(cfg, delay_model='fixed'), s, pname, libs=None, collect=collect)
    return {'base': Library(rows, fresh), 'ewm': Library(rows_ewm, fresh), 'kf': Library(rows_kf, fresh)}
