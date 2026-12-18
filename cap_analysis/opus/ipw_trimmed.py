# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""CAP (Claude Opus): IPW with weights trimmed at the 99.9th percentile (Figure 2; SI Table S3).

Point estimates on the full calibration sample, then a bootstrap that follows
bootstrap_cap_opus.py: each replicate resamples the calibration set within
sub-population (collapsed to count weights), the in-distribution test pool and both
OOD pools, redraws the reweighted scenarios and refits the propensity model.

Usage (repo root): python cap_analysis/opus/ipw_trimmed.py [--n-boot 100]
"""
import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from common.ipw_trim import ipw_trimmed, summarize, write  # noqa: E402

DATA_DIR = os.path.join(HERE, '..', 'data')
OPUS_BINARY = os.environ.get('OPUS_BINARY', 'opus-4-6-api-binary')
OPUS_PYN = os.environ.get('OPUS_PYN', 'opus-4-6-api-pyn')
CAL_SUBPOPS = ['Denmark_parliamentary_question', 'Spain_parliamentary_question',
               'United States_bill', 'Belgium_newspaper']
CAT = ['country', 'doc_type', 'party']
NUM = ['decade', 'text_len']
N = 5000
Y = 'law_crime'


def load():
    """Data, split and scenarios as in run_cap_opus.py."""
    sample = pd.read_csv(os.path.join(DATA_DIR, 'opus_30k_sample.csv'))
    sample['party'] = sample['party'].fillna('unknown')
    sample['text_len'] = sample['text'].str.len()
    binary = pd.read_csv(os.path.join(DATA_DIR, 'inference_output', OPUS_BINARY, 'merged.csv')
                         ).drop_duplicates(subset='id', keep='first')
    pyn = pd.read_csv(os.path.join(DATA_DIR, 'inference_output', OPUS_PYN, 'merged.csv'))
    data = sample.merge(binary[['id', 'answer']], on='id', how='left')
    data = data.merge(pyn[['id', 'score']], on='id', how='left')
    data = data.dropna(subset=['answer'])
    cal_parts, test_parts = [], []
    for key in CAL_SUBPOPS:
        sub = data[data['subpop'] == key].copy()
        cal, test = train_test_split(sub, test_size=0.33, random_state=42, stratify=sub[Y])
        cal_parts.append(cal)
        test_parts.append(test)
    cal = pd.concat(cal_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    return (cal, test, data[data['subpop'] == 'Spain_media'].copy(),
            data[data['subpop'] == 'Belgium_tv_news'].copy())


def scenarios(test, ood_s, ood_b, rs, resample_ood):
    w_c = np.where(test['country'] == 'Belgium', 5.0, 1.0)
    w_d = np.where(test['doc_type'] == 'bill', 5.0, 1.0)
    n = min(N, len(test))
    return {
        'Baseline': test.sample(n, replace=True, random_state=rs),
        'Country shift': test.sample(n, weights=w_c / w_c.sum(), replace=True, random_state=rs),
        'Doc-type shift': test.sample(n, weights=w_d / w_d.sum(), replace=True, random_state=rs),
        'Spain media': ood_s.sample(len(ood_s), replace=True, random_state=rs) if resample_ood else ood_s,
        'Belgium TV': ood_b.sample(len(ood_b), replace=True, random_state=rs) if resample_ood else ood_b,
    }


def prop_X(cal, target):
    X = pd.concat([cal[CAT + NUM], target[CAT + NUM]], ignore_index=True)
    for c in CAT:
        X[c] = X[c].astype(str).astype('category')
    return X, np.r_[np.zeros(len(cal)), np.ones(len(target))]


def errors(cal, targets, b=None):
    return {k: (ipw_trimmed(cal, t, Y, prop_X, b) - t[Y].mean()) * 100 for k, t in targets.items()}


def collapse(df):
    g = df.groupby('_row', sort=False)
    out = g.head(1).copy()
    out['w'] = g.size().reindex(out['_row']).to_numpy()
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-boot', type=int, default=100)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    cal0, test, ood_s, ood_b = load()
    points = errors(cal0, scenarios(test, ood_s, ood_b, 42, resample_ood=False))
    print({k: round(v, 2) for k, v in points.items()}, flush=True)
    cal0['_row'] = np.arange(len(cal0))
    seeds = np.random.default_rng(a.seed).integers(2**31, size=a.n_boot)
    reps, t0 = [], time.time()
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        rs = int(rng.integers(2**31))
        cal = collapse(pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(2**31)))
                                  for _, g in cal0.groupby('subpop')]))
        tp = test.sample(len(test), replace=True, random_state=int(rng.integers(2**31)))
        reps.append(errors(cal, scenarios(tp, ood_s, ood_b, rs, resample_ood=True),
                           b=cal['w'].to_numpy(float)))
        print(f'{i + 1}/{a.n_boot} ({time.time() - t0:.0f}s)', flush=True)
    write('cap', summarize(points, reps), a.n_boot)


if __name__ == '__main__':
    main()
