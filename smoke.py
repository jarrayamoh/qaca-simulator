"""Smoke run (about 2 minutes): stale scenario, seed 1001, Risk-cache and QACA with the archived cost model and frozen
settings. Prints the metrics and compares them with smoke_expected.json (taken from results/main.csv).
Outcomes are deterministic given the cost model; measured CPU times are machine-specific and are not compared."""
import json, sys
import numpy as np
from dataclasses import replace
import qaca_sim as q

fr = json.load(open('results/frozen_stale.json'))
cfg = replace(q.Config(delay_model='measured'), P=1.0, tel_delay=(0.1, 0.3),
              **{k: fr[k] for k in ('beta', 'kappa', 'eta', 'age_threshold', 'random_p', 'gap_threshold', 'kf_q', 'kf_r')})
libs = q.calibrate(cfg, [101, 102, 103])
exp = json.load(open('smoke_expected.json'))
ok = True
for pol in ['Risk-cache', 'QACA']:
    r = q.run(cfg, 1001, pol, libs)
    for k, v in exp[pol].items():
        good = abs(r[k] - v) <= 1e-9 * max(1.0, abs(v))
        ok &= good
        print(f'{pol:11s} {k:15s} {r[k]:.9g}  expected {v:.9g}  {"ok" if good else "MISMATCH"}')
sys.exit(0 if ok else 1)
