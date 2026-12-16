"""Experiment orchestration for simulator v3.1: calibrate -> validate -> freeze -> test.

Resumable: each finished job is one row of results/<name>.csv, identified by its key (KEYS). Finished jobs are skipped.
--force reruns every job of the invoked stage; --force-policy=A,B reruns only the jobs of those policies. A rerun job
replaces its old row (upsert by key, atomic rewrite); it never adds a duplicate. Every invocation writes a manifest
(results/manifest/<label>.json) listing the job keys and raw-log files it is responsible for; the analysis checks the
CSVs and raw logs against the manifests before it starts.

Every configuration dimension that varies within a scenario name must be part of the key; the remaining fields of the
configuration are hashed per scenario name (results/scenario_digests.json) and a mismatch stops the run."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json, sys, time, hashlib, tempfile, warnings
from dataclasses import asdict
import numpy as np, pandas as pd
from dataclasses import replace
from multiprocessing import Pool
import qaca_sim as q

CAL_SEEDS = [101, 102, 103]
VAL_SEEDS = [401, 402, 403, 404, 405]
TEST_SEEDS = list(range(1001, 1031))
CONF_SEEDS = list(range(3001, 3031))          # v5 confirmation (simulator v3.0), superseded
CONF2_SEEDS = list(range(6001, 6031))         # v6 confirmation (simulator v3.1), plan written and hashed first
AUDIT_SEEDS = list(range(5001, 5007))
TUNE2_SEEDS = list(range(7001, 7021))         # release 3.1.3: tuning for the second confirmation (fresh)
CONF3_BASE = 8000                               # second confirmation seeds: 8001 ... 8000 + n, n fixed by the plan

def _read_text(p):
    with open(p) as f_:
        return f_.read()


OUT = 'results'
os.makedirs(OUT + '/raw', exist_ok=True)
FORCE = '--force' in sys.argv
MANIFEST_ONLY = '--manifest-only' in sys.argv      # rewrite the stage manifest from the job list and run nothing
REPLACE_MANIFEST = '--replace-manifest' in sys.argv   # allow a label to be given a changed job set on purpose
FORCE_POL = set(next((a.split('=', 1)[1].split(',') for a in sys.argv if a.startswith('--force-policy=')), []))
SIM_VERSION = q.SIM_VERSION
os.makedirs(OUT + '/manifest', exist_ok=True)

PRIMARY = q.Config(delay_model='measured')
STALE = replace(PRIMARY, P=1.0, tel_delay=(0.1, 0.3))
LIBS = {}


def lib_for(name, cfg):
    if name not in LIBS:
        LIBS[name] = q.calibrate(cfg, CAL_SEEDS)
    return LIBS[name]


def frozen(name):
    fr = json.loads(_read_text(f'{OUT}/frozen_{name}.json'))
    base = PRIMARY if name == 'primary' else STALE
    return replace(base, **{k: fr[k] for k in ('beta', 'kappa', 'eta', 'age_threshold', 'random_p', 'gap_threshold', 'kf_q', 'kf_r') if k in fr})


KEYS = ['scenario', 'tag', 'policy', 'seed', 'eta', 'kappa', 'beta', 'age_threshold', 'random_p', 'P', 'K', 'S',
        'rtt_scale', 'rho', 'M', 'queue_aware', 'gap_threshold', 'push_delta', 'kf_q', 'kf_r']
TYPES = [str, str, str, int, float, float, float, float, float, float, int, int, float, float, int, bool, float, float, float, float]


def _norm(v):
    return tuple(round(t(x), 9) if t is float else t(x) for t, x in zip(TYPES, v))


def _key(scen, cfg, pol, seed, tag):
    return _norm((scen, tag, pol, seed, cfg.eta, cfg.kappa, cfg.beta, cfg.age_threshold, cfg.random_p, cfg.P, cfg.K, cfg.S,
                  cfg.rtt_scale, cfg.rho, cfg.n_edge + cfg.n_cloud, cfg.queue_aware, cfg.gap_threshold, cfg.push_delta,
                  cfg.kf_q, cfg.kf_r))


# configuration fields represented in KEYS (M stands for n_edge + n_cloud, which also enter the scenario digest)
KEY_FIELDS = ['eta', 'kappa', 'beta', 'age_threshold', 'random_p', 'P', 'K', 'S', 'rtt_scale', 'rho', 'queue_aware',
              'gap_threshold', 'push_delta', 'kf_q', 'kf_r']


def cfg_digest(cfg):
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]


def base_digest(cfg):
    d = {k: v for k, v in asdict(cfg).items() if k not in KEY_FIELDS}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def check_scenarios(jobs):
    path = f'{OUT}/scenario_digests.json'
    known = json.loads(_read_text(path)) if os.path.exists(path) else {}
    for scen, cfg, *_ in jobs:
        dg = base_digest(cfg)
        if known.setdefault(scen, dg) != dg:
            sys.exit(f'ERROR: scenario name {scen!r} is used with a configuration that differs outside the key fields '
                     f'({dg} != {known[scen]}); give it a new scenario name or add the field to KEYS.')
    with open(path + '.tmp', 'w') as f:
        json.dump(known, f, indent=1, sort_keys=True)
    os.replace(path + '.tmp', path)


def raw_name(scen, pol, seed, tag):
    return f"{tag}_{scen}_{pol}_{seed}.npz"


def _job(a):
    scen, cfg, pol, seed, tag, keep = a
    t0 = time.time()
    r = q.run(cfg, seed, pol, LIBS[scen], log_tasks=keep, counterfactual=keep)
    if keep:
        fn = f"{OUT}/raw/{raw_name(scen, pol, seed, tag)}"
        np.savez_compressed(fn + '.tmp.npz', tasks=r.pop('tasks'), bounds=r.pop('bounds'), cf=r.pop('cf'))
        os.replace(fn + '.tmp.npz', fn)
    r.update(scenario=scen, tag=tag, wall_s=time.time() - t0, eta=cfg.eta, kappa=cfg.kappa, beta=cfg.beta,
             age_threshold=cfg.age_threshold, random_p=cfg.random_p, P=cfg.P, K=cfg.K, S=cfg.S, rtt_scale=cfg.rtt_scale,
             rho=cfg.rho, M=cfg.n_edge + cfg.n_cloud, queue_aware=cfg.queue_aware, gap_threshold=cfg.gap_threshold,
             push_delta=cfg.push_delta, kf_q=cfg.kf_q, kf_r=cfg.kf_r, sim_version=SIM_VERSION, cfg_digest=cfg_digest(cfg))
    return r


_LABELS = set()                      # manifest labels written by this process


def _read(path):
    """Existing stage CSV, or None if it is absent or holds no rows and no header."""
    try:
        return pd.read_csv(path) if os.path.exists(path) else None
    except pd.errors.EmptyDataError:
        return None


def _write_atomic(df, path):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.csv'); os.close(fd)
    df.to_csv(tmp, index=False); os.replace(tmp, path)


def run_jobs(jobs, fname, label=None):
    path = f"{OUT}/{fname}.csv"
    label = label or '_'.join([fname] + [a for a in sys.argv[1:] if not a.startswith('--')])
    if label in _LABELS:
        sys.exit(f'ERROR: two run_jobs calls in one invocation use the manifest label {label!r}; give each its own label')
    _LABELS.add(label)
    check_scenarios(jobs)
    keys = [_key(j[0], j[1], j[2], j[3], j[4]) for j in jobs]
    if len(set(keys)) != len(keys):
        sys.exit(f'ERROR: stage {label} defines duplicate job keys')
    manifest = dict(csv=f'{fname}.csv', keys=[list(k) for k in keys], digests=[cfg_digest(j[1]) for j in jobs],
                    raw=[raw_name(j[0], j[2], j[3], j[4]) for j in jobs if j[5]], sim_version=SIM_VERSION, label=label)
    prev_path = f'{OUT}/manifest/{label}.json'
    if os.path.exists(prev_path):                       # guard across invocations: a label names one job set
        prev = json.loads(_read_text(prev_path))
        if prev['csv'] != manifest['csv']:
            sys.exit(f'ERROR: manifest label {label!r} already belongs to {prev["csv"]}, not {manifest["csv"]}; '
                     f'use another label')
        if sorted(map(tuple, prev['keys'])) != sorted(map(tuple, manifest['keys'])) and not REPLACE_MANIFEST:
            sys.exit(f'ERROR: manifest label {label!r} already lists a different job set for {fname}.csv; use another '
                     f'label, or pass --replace-manifest if the stage definition was changed on purpose')
    with open(f'{OUT}/manifest/{label}.json.tmp', 'w') as f:
        json.dump(manifest, f)
    os.replace(f'{OUT}/manifest/{label}.json.tmp', f'{OUT}/manifest/{label}.json')
    old = _read(path)
    done = set()
    if old is not None:
        ok = [_norm(r) for r in old[KEYS].itertuples(index=False)]
        if len(set(ok)) != len(ok):
            sys.exit(f'ERROR: {path} contains duplicate job keys; repair it before running')
        done = set(ok)
    if MANIFEST_ONLY:
        print(f'{fname} [{label}]: manifest written for {len(jobs)} jobs (nothing run)', flush=True)
        return old if old is not None else pd.DataFrame()
    rerun = lambda j: FORCE or j[2] in FORCE_POL
    raw_missing = lambda j: j[5] and not os.path.exists(f"{OUT}/raw/{raw_name(j[0], j[2], j[3], j[4])}")
    todo = [j for j, k in zip(jobs, keys) if k not in done or rerun(j) or raw_missing(j)]   # a lost raw log is regenerated
    print(f'{fname} [{label}]: {len(jobs) - len(todo)} done, {len(todo)} to run', flush=True)
    if old is not None and todo:                       # upsert: drop the rows that are about to be regenerated
        drop = {_key(j[0], j[1], j[2], j[3], j[4]) for j in todo}
        keep = [_norm(r) not in drop for r in old[KEYS].itertuples(index=False)]
        _write_atomic(old[keep], path)
    for scen, cfg, *_ in todo:
        lib_for(scen, cfg)
    buf = []

    def flush():
        cur = _read(path)
        new = pd.DataFrame(buf)
        if cur is None:
            _write_atomic(new, path)
            buf.clear()                   # release 3.1.3 fix: 3.1.2 returned here without clearing the buffer
            return
        with warnings.catch_warnings():   # pandas 2.x warns when a batch has an all-NA column; CSV output is unchanged
            warnings.filterwarnings('ignore', message='The behavior of DataFrame concatenation with empty or all-NA',
                                    category=FutureWarning)
            _write_atomic(pd.concat([cur, new], ignore_index=True), path)
        buf.clear()

    with Pool(2) as p:
        for r in p.imap_unordered(_job, todo, chunksize=1):
            buf.append(r)
            if len(buf) >= 10:
                flush()
    if buf:
        flush()
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
