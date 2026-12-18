# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Learning curve, ACS application (SI Section S9, Figure S5, Table S6).

Data load, splits, logistic base model, features and age-shift scenarios as in
run_acs.py. Refits isotonic recalibration and MCGrad (and the CC/RG threshold
parameters) on subsamples of the calibration set (stratified by state; 50 per size).
The base model and the target samples are fixed (rs=42, as in the paper).

Usage (repo root): python acs_analysis/learning_curve.py [--reps 50] [--workers 12]
Writes results/learning_curve_acs.csv.
"""
import argparse
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

NS = [250, 500, 1000, 2000, 5000, 20000, 100000]
TRAIN_STATES = ["TX", "MI", "PA", "OH", "IL", "GA", "NC", "VA"]
OOD_STATES = ["CA", "NY", "FL", "WA", "AZ", "CO"]
SURVEY_YEARS = ["2016", "2017", "2018"]
BASE = 'base_model_prediction'
AGE_SHIFTS = {'Original': 'original', 'Young-skewed': 'young',
              'Old-skewed': 'old', 'Bimodal': 'bimodal'}
G = {}


def prep(cache):
    from sklearn.model_selection import train_test_split
    from helpers import (LABEL_COLUMN, create_logistic_pipeline,
                         load_acs_employment_data, resample_with_age_shift)
    train_source_df = load_acs_employment_data(states=TRAIN_STATES, survey_years=SURVEY_YEARS,
                                               include_state=True, include_year=True)
    ood_df = load_acs_employment_data(states=OOD_STATES, survey_years=SURVEY_YEARS,
                                      include_state=True, include_year=True)
    train_df, test_df = train_test_split(
        train_source_df, test_size=0.30, random_state=42,
        stratify=train_source_df[[LABEL_COLUMN, "STATE"]].apply(tuple, axis=1))
    model_train_df, calibration_df = train_test_split(
        train_df, test_size=0.30, random_state=42,
        stratify=train_df[[LABEL_COLUMN, "STATE"]].apply(tuple, axis=1))
    test_df, calibration_df, ood_df = test_df.copy(), calibration_df.copy(), ood_df.copy()
    feature_cols = [c for c in model_train_df.columns if c not in [LABEL_COLUMN, "STATE", "YEAR"]]
    pipe = create_logistic_pipeline()
    pipe.fit(model_train_df[feature_cols], model_train_df[LABEL_COLUMN].astype(int).to_numpy())
    for df in [calibration_df, test_df, ood_df]:
        df[BASE] = pipe.predict_proba(df[feature_cols])[:, 1]
    targets = {}
    for name, s in AGE_SHIFTS.items():
        targets[('within', name)] = resample_with_age_shift(test_df, shift=s, random_state=42)
        targets[('ood', name)] = resample_with_age_shift(ood_df, shift=s, random_state=42)
    with open(cache, 'wb') as f:
        pickle.dump((calibration_df.reset_index(drop=True), targets), f)
    print(f'Calibration set: {len(calibration_df):,}', flush=True)


def init_worker(cache):
    os.environ['OMP_NUM_THREADS'] = '1'
    import logging
    logging.disable(logging.WARNING)
    with open(cache, 'rb') as f:
        G['cal'], G['tg'] = pickle.load(f)


def run_one(args):
    import numpy as np
    import pandas as pd
    from mcgrad import methods as mm
    from helpers import (BINARY_COLUMNS, CATEGORICAL_COLUMNS, LABEL_COLUMN, NUMERICAL_COLUMNS,
                         calibrate_threshold_prevalence_matching,
                         estimate_classifier_error_rates)
    n, rep = args
    full = G['cal']
    rng = np.random.default_rng(1000 * rep + n)
    sizes = full['STATE'].value_counts()
    alloc = (sizes / sizes.sum() * n).round().astype(int)
    cal = pd.concat([full[full['STATE'] == k].sample(n=int(alloc[k]),
                     random_state=int(rng.integers(1 << 31))) for k in sizes.index],
                    ignore_index=True)
    cat, num = CATEGORICAL_COLUMNS + BINARY_COLUMNS, NUMERICAL_COLUMNS
    t0 = time.time()
    iso = mm.IsotonicRegression().fit(cal, BASE, LABEL_COLUMN)
    mc = mm.MCGrad().fit(cal, BASE, LABEL_COLUMN, categorical_feature_column_names=cat,
                         numerical_feature_column_names=num)
    thr = calibrate_threshold_prevalence_matching(cal[LABEL_COLUMN], cal[BASE])
    tpr, fpr = estimate_classifier_error_rates(cal[LABEL_COLUMN], cal[BASE], thr)
    d = tpr - fpr
    rows = []
    for (grp, name), tgt in G['tg'].items():
        tp = tgt[LABEL_COLUMN].mean()
        ap = (tgt[BASE] >= thr).mean()
        est = {
            'CC': ap,
            'RG': np.clip((ap - fpr) / d, 0, 1) if abs(d) > 1e-10 else ap,
            'Isotonic': iso.predict(tgt, BASE).mean(),
            'MCGrad': mc.predict(tgt, BASE, categorical_feature_column_names=cat,
                                 numerical_feature_column_names=num).mean(),
        }
        for m, v in est.items():
            rows.append(dict(n=n, rep=rep, group=grp, scenario=name, method=m,
                             err_pp=(v - tp) * 100))
    return rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--cache', default=os.path.join(REPO, 'results', 'acs_lc_cache.pkl'))
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'learning_curve_acs.csv'))
    a = ap.parse_args()
    import multiprocessing as mp
    import pandas as pd
    t0 = time.time()
    if not os.path.exists(a.cache):
        prep(a.cache)
    print(f'prep {time.time() - t0:.0f}s', flush=True)
    # largest n first so long tasks don't straggle at the end
    tasks = [(n, r) for n in sorted(NS, reverse=True) for r in range(a.reps)]
    rows = []
    with mp.get_context('spawn').Pool(a.workers, initializer=init_worker,
                                      initargs=(a.cache,)) as pool:
        for i, (r, dt) in enumerate(pool.imap_unordered(run_one, tasks)):
            rows += r
            if i % 10 == 0:
                print(f'{i + 1}/{len(tasks)} done, {time.time() - t0:.0f}s (last fit {dt:.0f}s)',
                      flush=True)
    pd.DataFrame(rows).sort_values(['n', 'rep', 'group', 'scenario', 'method']).to_csv(a.out, index=False)
    print(f'Wrote {a.out}; total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
