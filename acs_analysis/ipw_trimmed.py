# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""ACS: IPW with weights trimmed at the 99.9th percentile (Figure 2; SI Table S2).

Data, split, classifier and scenarios come from bootstrap_acs.py (which mirrors
run_acs.py). Point estimates on the full calibration sample; each bootstrap
replicate resamples the calibration set (collapsed to count weights), the
in-distribution test pool and the OOD pool, and redraws the age-shifted targets.

Usage (repo root): python acs_analysis/ipw_trimmed.py [--n-boot 50]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
import argparse
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from bootstrap_acs import prepare, SHIFTS, ALL_FEATURE_COLS, CAT_SEG, collapse, _boot  # noqa: E402
from helpers import LABEL_COLUMN, resample_with_age_shift  # noqa: E402
from common.ipw_trim import ipw_trimmed, summarize, write  # noqa: E402


def prop_X(cal, target):
    X = pd.concat([cal[ALL_FEATURE_COLS], target[ALL_FEATURE_COLS]], ignore_index=True)
    for c in CAT_SEG:
        X[c] = X[c].astype(str).astype('category')
    return X, np.r_[np.zeros(len(cal)), np.ones(len(target))]


def errors(cal, test, ood, rs):
    b = cal['w'].to_numpy(float)
    out = {}
    for setting, pool in [('In-Dist', test), ('OOD', ood)]:
        for name, shift in SHIFTS.items():
            t = resample_with_age_shift(pool, shift=shift, random_state=rs)
            out[f'{setting}|{name}'] = (ipw_trimmed(cal, t, LABEL_COLUMN, prop_X, b)
                                        - t[LABEL_COLUMN].mean()) * 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-boot', type=int, default=50)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    cal, test, ood = prepare()
    points = errors(cal, test, ood, rs=42)
    print({k: round(v, 2) for k, v in points.items()}, flush=True)
    seeds = np.random.default_rng(a.seed).integers(2**31, size=a.n_boot)
    reps, t0 = [], time.time()
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        reps.append(errors(collapse(_boot(cal, rng)), _boot(test, rng), _boot(ood, rng),
                           rs=int(rng.integers(2**31))))
        print(f'{i + 1}/{a.n_boot} ({time.time() - t0:.0f}s)', flush=True)
    write('acs', summarize(points, reps), a.n_boot)


if __name__ == '__main__':
    main()
