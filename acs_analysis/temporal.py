# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""ACS temporal shift (SI Section S10, Table S8).

Train the logistic regression and fit calibrators exactly as acs_analysis/run_acs.py
(training states, 2016-2018, same splits and seeds), then estimate the employment
rate in later survey years (2019, 2021, 2022, 2023; 2020 skipped: experimental release)
for the training states and the held-out states. Targets are the full state x year
populations (no age reweighting).

Feature specs for the calibration step (the LR never sees YEAR, as in run_acs.py):
  paper   : MCGrad numerical = [AGEP, SCHL]          (run_acs.py loads YEAR but does not use it)
  year    : MCGrad numerical = [AGEP, SCHL, YEAR]    (later years are out of support)
IPW propensity uses the same feature set as the corresponding MCGrad spec.

2019+ PUMS replaced RELP with RELSHIPP; we map RELSHIPP onto the RELP codes
(see RELSHIPP_TO_RELP). Needs the later-year files (download_acs_later.py). Run from repo root:
  python acs_analysis/temporal.py
Writes results/temporal_acs/.
"""
import argparse
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')
logging.getLogger('mcgrad').setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from folktables import ACSDataSource, ACSEmployment
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from mcgrad import methods as mcgrad_methods

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from helpers import (  # noqa: E402
    BINARY_COLUMNS, CATEGORICAL_COLUMNS, LABEL_COLUMN, NUMERICAL_COLUMNS,
    create_logistic_pipeline, load_acs_employment_data,
    calibrate_threshold_prevalence_matching, estimate_classifier_error_rates,
)

TRAIN_STATES = ["TX", "MI", "PA", "OH", "IL", "GA", "NC", "VA"]
OOD_STATES = ["CA", "NY", "FL", "WA", "AZ", "CO"]
SURVEY_YEARS = ["2016", "2017", "2018"]
LATER_YEARS = ["2019", "2021", "2022", "2023"]
ALL_FEATURE_COLS = NUMERICAL_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS
BASE = 'base_model_prediction'
ROOT = os.path.join(REPO, 'data', 'acs')

# 2019+ RELSHIPP -> pre-2019 RELP. Same-sex spouse -> spouse; same-sex partner ->
# unmarried partner; roommate/housemate (34) absorbs the old roomer/boarder (11).
RELSHIPP_TO_RELP = {20: 0, 21: 1, 23: 1, 22: 13, 24: 13, 25: 2, 26: 3, 27: 4, 28: 5, 29: 6,
                    30: 7, 31: 8, 32: 9, 33: 10, 34: 12, 35: 14, 36: 15, 37: 16, 38: 17}


def load_later(states, year):
    """Mirror of helpers.load_acs_employment_data(include_state=True, include_year=True)
    with RELSHIPP harmonization for 2019+."""
    src = ACSDataSource(survey_year=year, horizon='1-Year', survey='person', root_dir=ROOT)
    dfs = []
    for st in states:
        raw = src.get_data(states=[st], download=True)
        if 'RELP' not in raw.columns:
            raw['RELP'] = raw['RELSHIPP'].map(RELSHIPP_TO_RELP)
            assert raw['RELP'].notna().all()
        X, y, _ = ACSEmployment.df_to_numpy(raw)
        d = pd.DataFrame(X, columns=ACSEmployment.features)
        d[LABEL_COLUMN] = y
        d['STATE'] = st
        d['YEAR'] = int(year)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df[NUMERICAL_COLUMNS] = df[NUMERICAL_COLUMNS].apply(pd.to_numeric, errors='coerce')
    df[BINARY_COLUMNS] = df[BINARY_COLUMNS].apply(pd.to_numeric, errors='coerce').astype('Int64')
    for c in CATEGORICAL_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors='coerce').astype('Int64')
    return df


def ipw_estimate(cal, target, features, cat, n_target_max=200_000):
    if len(target) > n_target_max:
        target = target.sample(n_target_max, random_state=42)
    X = pd.concat([cal[features], target[features]], ignore_index=True)
    for c in cat:
        X[c] = X[c].astype(str).astype('category')
    z = np.r_[np.zeros(len(cal)), np.ones(len(target))]
    p = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, z):
        clf = LGBMClassifier(random_state=42, verbose=-1).fit(X.iloc[tr], z[tr])
        p[te] = clf.predict_proba(X.iloc[te])[:, 1]
    p = p[:len(cal)]
    w = p / np.maximum(1 - p, 1e-10)
    return float(np.clip(np.average(cal[LABEL_COLUMN].values, weights=w), 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'temporal_acs'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)
    t00 = time.time()

    # --- identical to run_acs.py
    train_source_df = load_acs_employment_data(states=TRAIN_STATES, survey_years=SURVEY_YEARS,
                                               root_dir=ROOT, include_state=True, include_year=True)
    ood_df = load_acs_employment_data(states=OOD_STATES, survey_years=SURVEY_YEARS,
                                      root_dir=ROOT, include_state=True, include_year=True)
    train_df, test_df = train_test_split(
        train_source_df, test_size=0.30, random_state=42,
        stratify=train_source_df[[LABEL_COLUMN, "STATE"]].apply(tuple, axis=1))
    model_train_df, calibration_df = train_test_split(
        train_df, test_size=0.30, random_state=42,
        stratify=train_df[[LABEL_COLUMN, "STATE"]].apply(tuple, axis=1))
    test_df, calibration_df, ood_df = test_df.copy(), calibration_df.copy(), ood_df.copy()
    feature_cols = [c for c in model_train_df.columns if c not in [LABEL_COLUMN, "STATE", "YEAR"]]
    pipeline = create_logistic_pipeline()
    pipeline.fit(model_train_df[feature_cols], model_train_df[LABEL_COLUMN].astype(int).to_numpy())

    targets = {('2016-18 (ref)', 'train states (test split)'): test_df,
               ('2016-18 (ref)', 'held-out states'): ood_df}
    for y in LATER_YEARS:
        try:
            targets[(y, 'train states')] = load_later(TRAIN_STATES, y)
            targets[(y, 'held-out states')] = load_later(OOD_STATES, y)
        except Exception as e:
            print(f'Year {y} unavailable: {e!r}; skipping')
    for df in [calibration_df] + list(targets.values()):
        df[BASE] = pipeline.predict_proba(df[feature_cols])[:, 1]
    print(f'Loaded + LR scored [{time.time() - t00:.0f}s]')

    THRESHOLD = calibrate_threshold_prevalence_matching(calibration_df[LABEL_COLUMN], calibration_df[BASE])
    tpr, fpr = estimate_classifier_error_rates(calibration_df[LABEL_COLUMN], calibration_df[BASE], THRESHOLD)
    print(f'cal n={len(calibration_df):,} threshold={THRESHOLD:.3f} TPR={tpr:.3f} FPR={fpr:.3f}')

    cat = CATEGORICAL_COLUMNS + BINARY_COLUMNS
    isotonic = mcgrad_methods.IsotonicRegression().fit(calibration_df, BASE, LABEL_COLUMN)
    specs = {'paper': NUMERICAL_COLUMNS, 'year': NUMERICAL_COLUMNS + ['YEAR']}
    for spec, num in specs.items():
        t0 = time.time()
        mc = mcgrad_methods.MCGrad().fit(calibration_df, BASE, LABEL_COLUMN,
                                         categorical_feature_column_names=cat,
                                         numerical_feature_column_names=num)
        print(f'MCGrad[{spec}] fit [{time.time() - t0:.0f}s]')
        rows = []
        for (yr, grp), tg in targets.items():
            tp = tg[LABEL_COLUMN].mean()
            ap_ = (tg[BASE] >= THRESHOLD).mean()
            r = {'year': yr, 'states': grp, 'n': len(tg), 'True': tp * 100,
                 'CC': (ap_ - tp) * 100,
                 'RG': (np.clip((ap_ - fpr) / (tpr - fpr), 0, 1) - tp) * 100,
                 'IPW': (ipw_estimate(calibration_df, tg, ALL_FEATURE_COLS + (['YEAR'] if spec == 'year' else []),
                                      cat) - tp) * 100,
                 'Isotonic': (isotonic.predict(tg, BASE).mean() - tp) * 100,
                 'MCGrad': (mc.predict(tg, BASE, categorical_feature_column_names=cat,
                                       numerical_feature_column_names=num).mean() - tp) * 100,
                 'LR_mean': (tg[BASE].mean() - tp) * 100}
            rows.append(r)
            print(f'  {yr} {grp}: done [{time.time() - t0:.0f}s]', flush=True)
        res = pd.DataFrame(rows)
        res.to_csv(os.path.join(a.out, f'errors_{spec}.csv'), index=False)
        print(f'\n=== ACS spec {spec} (MCGrad numerical={num}); signed error, pp; True in %')
        print(res.round(2).to_string(index=False))
    print(f'Total {time.time() - t00:.0f}s')


if __name__ == '__main__':
    main()
