"""Measurement core shared by measure_k.py and measure_k2.py (copied verbatim from measure_k.py)."""
import os
import json
import numpy as np
from dataclasses import replace
import qaca_sim as q

base = q.Config(P=1.0, tel_delay=(0.1, 0.3), beta=10.0, kappa=1.0, eta=0.4, warmup=2, measure=6, delay_model='fixed')
libs = q.calibrate(base, [101])
SEEDS = [901, 902, 903]


def mean_cost(cfg, pol):
    v = []
    for rep in range(2):
        for s in SEEDS:
            rec = q.run(cfg, s, pol, libs, log_tasks=True)['tasks']
            v.append((rec[:, 17] + rec[:, 18]).mean() / 1e9)
    return float(np.mean(v)), float(np.std(v) / np.mean(v))


