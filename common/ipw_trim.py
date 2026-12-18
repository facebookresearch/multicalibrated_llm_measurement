# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""IPW with weights trimmed at the 99.9th percentile (main text Figure 2; SI Section S1.9).

Propensity P(target | x): 5-fold cross-fitted LightGBM (default parameters), as in the
untrimmed IPW baseline. Weights are the propensity odds for calibration rows, times
optional bootstrap count weights b, capped at their 99.9th percentile; the estimate is
the normalized (Hajek) weighted mean of Y in the calibration sample.
"""
import json
import os

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

TRIM_Q = 99.9
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper', 'images',
                        'ipw_trimmed.json')


def crossfit_propensity(X, z, sw=None, n_jobs=-1, seed=42):
    p = np.zeros(len(X))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in folds.split(X, z):
        clf = LGBMClassifier(random_state=seed, verbose=-1, n_jobs=n_jobs)
        clf.fit(X.iloc[tr], z[tr], sample_weight=None if sw is None else sw[tr])
        p[te] = clf.predict_proba(X.iloc[te])[:, 1]
    return p


def ipw_trimmed(cal, target, y_col, prop_X, b=None, q=TRIM_Q):
    """Trimmed-IPW estimate of the target mean of y_col.

    prop_X(cal, target) -> (feature DataFrame, z) with calibration rows first.
    """
    n_c, n_t = len(cal), len(target)
    b = np.ones(n_c) if b is None else np.asarray(b, float)
    X, z = prop_X(cal, target)
    sw = None if (b == 1).all() else np.r_[b, np.ones(n_t)]
    p = crossfit_propensity(X, z, sw)[:n_c]
    w = b * p / np.maximum(1 - p, 1e-10)
    w = np.minimum(w, np.percentile(w, q))
    return float(np.clip(np.average(cal[y_col].to_numpy(float), weights=w), 0, 1))


def summarize(points, reps):
    """points: scenario -> error (pp); reps: list of scenario -> error (pp)."""
    out = {}
    for k, v in points.items():
        r = [rep[k] for rep in reps]
        out[k] = {'point': v,
                  'ci_low': float(np.percentile(r, 2.5)) if r else None,
                  'ci_high': float(np.percentile(r, 97.5)) if r else None}
    return out


def write(app, result, n_boot):
    """Update the entry for one application ('acs' or 'cap') in paper/images/ipw_trimmed.json."""
    d = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    d[app] = result
    d.setdefault('n_boot', {})[app] = n_boot
    d['note'] = ('IPW with weights trimmed at the 99.9th percentile; point estimates on the full '
                 'calibration sample; 95% percentile intervals from bootstrap replicates (n_boot).')
    with open(OUT_JSON, 'w') as f:
        json.dump(d, f, indent=1)
    print(f'Saved {OUT_JSON} [{app}]')
