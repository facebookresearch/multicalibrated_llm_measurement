# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""
Llama 3.3 70B replication (SI Section S2, Table S1; Llama rows of Table S5).

Uses the first-token probability P(Yes)/(P(Yes)+P(No)) and the generated Yes/No
token for all 105,000 documents (inference_output/llama-70b/full_scores.csv,
produced by inference/llm_inference_logprob.py). Writes
paper/images/llama_calibration.json and paper/images/llama_biases.json;
label_variant.py adds MCGrad on the Yes/No label.

Usage (repo root):
    python cap_analysis/llama/run_llama.py

Requires cap_analysis/data/full_sample.csv (built by cap_analysis/prepare_data.py).
"""
import json
import logging
import os
import warnings

# Silence FutureWarnings from sklearn/pandas/mcgrad — they don't affect numerical
# correctness here.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
logging.getLogger('mcgrad').setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from mcgrad import methods as mcgrad_methods
from mcgrad.metrics import MulticalibrationError

np.random.seed(42)

# Resolve paths relative to this file so the script runs from any cwd.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')

LABEL = 'law_crime'
SUBPOP_MAP = {
    ('Denmark', 'parliamentary_question'): 'denmark_questions',
    ('Spain', 'parliamentary_question'): 'spain_questions',
    ('Spain', 'media'): 'spain_media',
    ('United States', 'bill'): 'us_bills',
    ('Belgium', 'tv_news'): 'belgium_tv',
    ('Belgium', 'newspaper'): 'belgium_newspaper',
}
CAL_SUBPOPS = ['denmark_questions', 'spain_questions', 'us_bills', 'belgium_newspaper']
CAT_FEATS = ['doc_type', 'country', 'party']
NUM_FEATS = ['decade']
N_TARGET = 20_000

# ============================================================
# 1. Load data
# ============================================================
print("Loading data...")
data_df = pd.read_csv(os.path.join(DATA_DIR, 'full_sample.csv'))
scores_df = pd.read_csv(os.path.join(
    DATA_DIR, os.environ.get('LLAMA_SCORES', 'inference_output/llama-70b/full_scores.csv')
))
assert (scores_df['id'].values == data_df['id'].values).all()  # row alignment check
data_df['llm_score'] = scores_df['score'].astype(float)

subpop_keys = pd.Series(list(zip(data_df['country'], data_df['doc_type'])))
data_df['subpop'] = subpop_keys.map(SUBPOP_MAP).fillna('unknown').values
data_df['decade'] = (data_df['year'] // 10) * 10
data_df['party'] = data_df['party'].fillna('unknown')

subpops = {key: data_df[data_df['subpop'] == key].copy() for key in SUBPOP_MAP.values()}

print(f"  Loaded {len(data_df):,} documents")
print(f"  Score range: [{data_df['llm_score'].min():.2f}, {data_df['llm_score'].max():.2f}]")
print(f"  Unique scores: {data_df['llm_score'].nunique()}")

# ============================================================
# 2. AUC by sub-population
# ============================================================
print("\nAUC by sub-population:")
for key, df in subpops.items():
    auc = roc_auc_score(df[LABEL], df['llm_score'])
    print(f"  {key:<25} AUC={auc:.3f}  N={len(df):,}  prev={df[LABEL].mean():.1%}")

# ============================================================
# 3. Calibration / test split
# ============================================================
cal_parts, test_parts = [], []
for key in CAL_SUBPOPS:
    sub = subpops[key]
    cal_frac = min(10_000 / len(sub), 0.67)
    cal, test = train_test_split(
        sub, test_size=1 - cal_frac, random_state=42, stratify=sub[LABEL],
    )
    cal_parts.append(cal)
    test_parts.append(test)
cal_df = pd.concat(cal_parts, ignore_index=True).copy()
test_df = pd.concat(test_parts, ignore_index=True).copy()

print(f"\nCalibration: {len(cal_df):,}, Test: {len(test_df):,}")
print(f"Cal prevalence: {cal_df[LABEL].mean():.3f}")

# ============================================================
# 4. Fit calibration methods
# ============================================================
print("\nFitting models...")
isotonic = mcgrad_methods.IsotonicRegression().fit(cal_df, 'llm_score', LABEL)
mcgrad = mcgrad_methods.MCGrad(save_training_performance=True)
mcgrad = mcgrad.fit(
    cal_df, 'llm_score', LABEL,
    categorical_feature_column_names=CAT_FEATS,
    numerical_feature_column_names=NUM_FEATS,
)

ood_spain = subpops['spain_media']
ood_belgium = subpops['belgium_tv']

for df in [test_df, ood_spain, ood_belgium]:
    df['iso_pred'] = isotonic.predict(df, 'llm_score')
    df['mc_pred'] = mcgrad.predict(
        df, 'llm_score',
        categorical_feature_column_names=CAT_FEATS,
        numerical_feature_column_names=NUM_FEATS,
    )

# ============================================================
# Calibration metrics before and after MCGrad (SI)
# ============================================================
# Global ECCE and MCE on held-out data, with MCE segments built from the
# same features MCGrad uses. Absolute values are in probability units.
def calibration_metrics(df, score_col, label_col, categorical, numerical):
    m = MulticalibrationError(
        df, label_col, score_col,
        categorical_segment_columns=categorical,
        numerical_segment_columns=numerical,
        precision_dtype='float64',
    )
    return {'ecce': float(m.global_ecce), 'ecce_sigma': float(m.global_ecce_sigma),
            'mce': float(m.mce), 'mce_sigma': float(m.mce_sigma)}


_calib = {
    name: {
        stage: calibration_metrics(df, col, LABEL, CAT_FEATS, NUM_FEATS)
        for stage, col in [('pre', 'llm_score'), ('post', 'mc_pred')]
    }
    for name, df in [('In-distribution test', test_df),
                     ('Spain media', ood_spain), ('Belgium TV', ood_belgium)]
}
IMG_DIR = os.path.join(SCRIPT_DIR, '..', '..', 'paper', 'images')
_dump_path = os.path.join(IMG_DIR, 'llama_calibration.json')
with open(_dump_path, 'w') as _f:
    json.dump(_calib, _f, indent=2)
print(f"  Saved {_dump_path}")

# ============================================================
# 5. Calibration parameters for CC, RG, SLD, IPW
# ============================================================
fpr_arr, tpr_arr, thresholds = roc_curve(cal_df[LABEL], cal_df['llm_score'])
THRESHOLD = float(thresholds[np.argmax(tpr_arr - fpr_arr)])
binary_cal = (cal_df['llm_score'] >= THRESHOLD).astype(int)
labels_cal = cal_df[LABEL].astype(int)
n_pos = (labels_cal == 1).sum()
n_neg = (labels_cal == 0).sum()
cal_tpr = ((binary_cal == 1) & (labels_cal == 1)).sum() / n_pos
cal_fpr = ((binary_cal == 1) & (labels_cal == 0)).sum() / n_neg
src_prev = cal_df[LABEL].mean()


def sld_estimate(scores, source_prevalence, max_iter=100, tol=1e-6):
    """Saerens-Latinne-Decaestecker (EMQ) prevalence estimator."""
    p_hat = source_prevalence
    for _ in range(max_iter):
        ratio_pos = p_hat / source_prevalence
        ratio_neg = (1 - p_hat) / (1 - source_prevalence)
        adjusted = (ratio_pos * scores) / (
            ratio_pos * scores + ratio_neg * (1 - scores)
        )
        p_new = adjusted.mean()
        if abs(p_new - p_hat) < tol:
            break
        p_hat = p_new
    return p_hat


def ipw_estimate(cal, target):
    """Inverse probability weighting prevalence estimate.

    The calibration-vs-target propensity is a default LightGBM classifier on
    the same features MCGrad uses, cross-fitted over 5 folds so each weight
    comes from a model that did not see that row.
    """
    features = CAT_FEATS + NUM_FEATS
    X = pd.concat([cal[features], target[features]], ignore_index=True)
    for c in CAT_FEATS:
        X[c] = X[c].astype(str).astype('category')
    z = np.r_[np.zeros(len(cal)), np.ones(len(target))]
    p = np.zeros(len(X))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in folds.split(X, z):
        clf = LGBMClassifier(random_state=42, verbose=-1)
        clf.fit(X.iloc[train_idx], z[train_idx])
        p[test_idx] = clf.predict_proba(X.iloc[test_idx])[:, 1]
    p = p[:len(cal)]
    w = p / np.maximum(1 - p, 1e-10)
    return np.clip(np.average(cal[LABEL].values, weights=w), 0, 1)


# ============================================================
# 6. Compute prevalence bias across scenarios
# ============================================================
def resample_country(df, random_state=42):
    weights = np.where(df['country'] == 'Belgium', 5.0, 1.0)
    weights = weights / weights.sum()
    return df.sample(
        n=min(N_TARGET, len(df)), weights=weights, replace=True,
        random_state=random_state,
    )


def resample_doctype(df, random_state=42):
    weights = np.where(df['doc_type'] == 'bill', 5.0, 1.0)
    weights = weights / weights.sum()
    return df.sample(
        n=min(N_TARGET, len(df)), weights=weights, replace=True,
        random_state=random_state,
    )


scenarios = {
    'Baseline':       test_df.sample(n=min(N_TARGET, len(test_df)), replace=True, random_state=42),
    'Country shift':  resample_country(test_df),
    'Doc-type shift': resample_doctype(test_df),
    'Spain media':    ood_spain.sample(n=min(N_TARGET, len(ood_spain)), replace=True, random_state=42),
    'Belgium TV':     ood_belgium.sample(n=min(N_TARGET, len(ood_belgium)), replace=True, random_state=42),
}

print(
    f"\n{'Scenario':<18} {'True':>6}  "
    f"{'CC':>7} {'RG':>7} {'SLD':>7} {'IPW':>7} {'Iso':>7} {'MCGrad':>7}"
)
print("-" * 75)

llama_biases = {}
for name, target in scenarios.items():
    true_prev = target[LABEL].mean()
    cc = (target['llm_score'] >= THRESHOLD).mean()
    denom = cal_tpr - cal_fpr
    if abs(denom) > 1e-10:
        rg = float(np.clip((cc - cal_fpr) / denom, 0, 1))
    else:
        rg = float(cc)
    # SLD assumes calibrated source posteriors, so it runs on the
    # isotonic-recalibrated scores rather than the raw scores.
    sld = sld_estimate(target['iso_pred'].values, src_prev)
    ipw = ipw_estimate(cal_df, target)
    iso = target['iso_pred'].mean()
    mc = target['mc_pred'].mean()

    def fmt_bias(estimate):
        return f"{(estimate - true_prev) * 100:+.1f}"

    llama_biases[name] = {'True': true_prev * 100, 'CC': (cc - true_prev) * 100, 'RG': (rg - true_prev) * 100,
                          'SLD': (sld - true_prev) * 100, 'IPW': (ipw - true_prev) * 100,
                          'Iso': (iso - true_prev) * 100, 'MC (score)': (mc - true_prev) * 100}
    print(
        f"{name:<18} {true_prev:>5.1%}  "
        f"{fmt_bias(cc):>7} {fmt_bias(rg):>7} {fmt_bias(sld):>7} "
        f"{fmt_bias(ipw):>7} {fmt_bias(iso):>7} {fmt_bias(mc):>7}"
    )

with open(os.path.join(IMG_DIR, 'llama_biases.json'), 'w') as _f:
    json.dump(llama_biases, _f, indent=2)
print("\nCC = Classify & Count, RG = Rogan-Gladen, SLD = Saerens-Latinne-Decaestecker")
print("IPW = Importance-weighted, Iso = Isotonic regression")
print(f"\nThreshold (Youden's J): {THRESHOLD:.4f}")
print("Done.")
