import numpy as np, pandas as pd, hashlib, os, json, glob, sys
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _read_text(p):
    with open(p) as f_:
        return f_.read()


R = 'results'; FIG = R + '/figures'; SUM = R + '/summaries'
os.makedirs(FIG, exist_ok=True); os.makedirs(SUM, exist_ok=True)
B = 10000            # bootstrap resamples (exploratory tables)
B_CONF = 100000      # bootstrap resamples (confirmation)


def _rng(key):
    h = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def boot(x, key, nb=B):
    """Percentile bootstrap of the mean over seeds; deterministic per series key."""
    x = np.asarray(x, float)
    out = np.empty(nb); r = _rng(key); done = 0
    while done < nb:                       # chunked to bound memory at B = 100,000
        k = min(10000, nb - done)
        idx = r.integers(len(x), size=(k, len(x)))
        out[done:done + k] = x[idx].mean(1); done += k
    return float(x.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def paired_diff(df, a, b, col='DMR', scale=100.0):
    pa = df[df.policy == a].set_index('seed')[col]; pb = df[df.policy == b].set_index('seed')[col]
    s = pa.index.intersection(pb.index).sort_values()
    return pd.Series((pa[s] - pb[s]).values * scale, index=s)


def paired(df, a, b, col='DMR', scale=100.0, key='', nb=B):
    d = paired_diff(df, a, b, col, scale)
    m, lo, hi = boot(d.values, f'paired|{key}|{a}|{b}|{col}', nb)
    nz = d.values[d.values != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 0 else 1.0
    return m, lo, hi, float(p), len(d)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def ci(m, lo, hi, d=1):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def sci(m, lo, hi, d=2):
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def need(path):
    """Fail loudly when an input the analysis depends on is missing."""
    if not os.path.exists(path):
        sys.exit(f'ERROR: required input {path} is missing; rerun the corresponding stage (see README).')
    return path


_MAN = None


def manifests():
    global _MAN
    if _MAN is None:
        _MAN = [json.loads(_read_text(m)) | {'_file': m} for m in sorted(glob.glob(f'{R}/manifest/*.json'))]
    return _MAN


LEGACY = 'legacy_rows_v30.json'


def _ver(x):
    return '' if pd.isna(x) else str(x)


def legacy_keys():
    """Whitelist of the reused simulator-v3.0 baseline rows that predate configuration digests (frozen file)."""
    p = f'{R}/{LEGACY}'
    if not os.path.exists(p):
        return {}
    from experiments import _norm
    w = json.loads(_read_text(p))
    return {csv: {_norm(tuple(k)) for k in keys} for csv, keys in w['rows'].items()}


def load_stage(csv):
    """Preflight for one stage CSV: every job listed by the stage manifests must be present exactly once; rows of
    QACA-family policies must come from simulator v3.1; every raw log the manifests list must exist. Rows that no
    manifest lists (superseded configurations) are excluded and counted."""
    from experiments import KEYS, _norm
    mans = [m for m in manifests() if m['csv'] == csv]
    if not mans:
        sys.exit(f'ERROR: no stage manifest for {csv}; rerun its stage')
    want = set(_norm(tuple(k)) for m in mans for k in m['keys'])
    d = pd.read_csv(need(f'{R}/{csv}'))
    k = [_norm(r) for r in d[KEYS].itertuples(index=False)]
    if len(set(k)) != len(k):
        sys.exit(f'ERROR: {csv} has duplicate job keys')
    miss = want - set(k)
    if miss:
        sys.exit(f'ERROR: {csv} lacks {len(miss)} of {len(want)} jobs listed by its manifests; rerun the stage')
    sel = d[[x in want for x in k]].copy()
    dig = {_norm(tuple(kk)): g for m in mans if 'digests' in m for kk, g in zip(m['keys'], m['digests'])}
    if not dig:
        sys.exit(f'ERROR: the manifests of {csv} carry no configuration digests; rebuild them (--manifest-only)')
    ks = [_norm(r) for r in sel[KEYS].itertuples(index=False)]
    gs = list(sel.cfg_digest) if 'cfg_digest' in sel else [None] * len(sel)
    bad = [kk for kk, g in zip(ks, gs) if isinstance(g, str) and dig.get(kk) != g]
    if bad:
        sys.exit(f'ERROR: {len(bad)} rows of {csv} were produced with a configuration that differs from the manifest')
    # A row without a digest is accepted only if it is a listed legacy row: a reused v3.0 baseline run, covered by
    # the cross-version check. Any newly generated row without a digest is rejected.
    legacy = legacy_keys().get(csv, set())
    nodig = [(kk, p, v) for kk, g, p, v in zip(ks, gs, sel.policy, [_ver(x) for x in sel.sim_version]) if not isinstance(g, str)]
    stray = [kk for kk, p, v in nodig if kk not in legacy or v not in ('nan', '') or p.startswith('QACA')]
    if stray:
        sys.exit(f'ERROR: {len(stray)} rows of {csv} carry no configuration digest and are not listed legacy v3.0 '
                 f'baseline rows (e.g. {stray[0]}); rerun them')
    sel.attrs['digest_checked'] = len(ks) - len(nodig)
    sel.attrs['legacy_rows'] = len(nodig)
    if 'sim_version' not in sel or not (sel[sel.policy.str.startswith('QACA')].sim_version.astype(str) == '3.1').all():
        sys.exit(f'ERROR: {csv} has QACA-family rows not produced by simulator v3.1')
    for m in mans:
        absent = [f for f in m['raw'] if not os.path.exists(f'{R}/raw/{f}')]
        if absent:
            sys.exit(f'ERROR: {len(absent)} raw logs listed by {m["_file"]} are missing (e.g. {absent[0]})')
    if len(sel) < len(d):
        print(f'[preflight] {csv}: {len(sel)} rows used, {len(d) - len(sel)} rows of superseded configurations ignored')
    return sel


def raw_list(prefix_csv, policies):
    out = []
    for m in manifests():
        if m['csv'] == prefix_csv:
            out += [f for f in m['raw'] if any(f'_{p}_' in f for p in policies)]
    return [f'{R}/raw/{f}' for f in sorted(set(out))]


COL = {'QACA': '#257de0', 'Risk-cache': '#f47230', 'Age-triggered': '#00b894', 'MCT-cache': '#f2a600',
       'Prediction-EWM': '#ee7fac', 'Prediction-Kalman': '#b0337a', 'Random-query': '#6a4ce2', 'Oracle-state': '#666666',
       'Gap-query': '#008a17', 'QACA-full': '#7fb2ec', 'Push-on-change': '#ec4647', 'Periodic': '#f47230'}
MK = {'QACA': 'o', 'Risk-cache': 's', 'Age-triggered': '^', 'MCT-cache': 'D', 'Prediction-EWM': 'v', 'Prediction-Kalman': '<',
      'Random-query': 'P', 'Oracle-state': 'x', 'Gap-query': 'h', 'QACA-full': 'o', 'Push-on-change': '*', 'Periodic': 's'}
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'figure.dpi': 300, 'savefig.bbox': 'tight', 'lines.linewidth': 1.8})
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)


def measure_len(tag, scenario):
    if str(tag).startswith('scale'):
        return 6.0
    if scenario == 'large':
        return 10.0
    return 30.0
