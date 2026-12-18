# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""CAP temporal shift (SI Section S10, Table S7).

Calibrate on CAP documents dated before CUTOFF (four in-distribution
sub-populations, 67% of pre-cutoff docs), then estimate law & crime prevalence
on later documents. Data prep, features and estimators follow
cap_analysis/opus/run_cap_opus.py. Two feature specs:
  with_decade : NUM = [decade, text_len]   (paper spec; 2010s decade is out of support)
  no_time     : NUM = [text_len]           (no time feature)

Usage (from repo root):
  python cap_analysis/opus/temporal.py [--cutoff 2005] [--boot 100] [--n-jobs 12]
Writes results/temporal_cap/.
"""
import argparse
import json
import logging
import os
import time
import warnings

warnings.filterwarnings('ignore')
logging.getLogger('mcgrad').setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedKFold, train_test_split
from mcgrad import methods as mcgrad_methods

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CAL_SUBPOPS = ['Denmark_parliamentary_question', 'Spain_parliamentary_question',
               'United States_bill', 'Belgium_newspaper']
OOD_SUBPOPS = ['Spain_media', 'Belgium_tv_news']
CAT_BIN = ['country', 'doc_type', 'party', 'llm_label']
CAT_PYN = ['country', 'doc_type', 'party']
SPECS = {'with_decade': ['decade', 'text_len'], 'no_time': ['text_len']}
METHODS = ['CC', 'RG', 'IPW', 'Isotonic', 'MC_bin', 'MC_score']


def load(outputs_dir, bin_sub, pyn_sub):
    sample = pd.read_csv(os.path.join(REPO, 'cap_analysis/data/opus_30k_sample.csv'))
    sample['party'] = sample['party'].fillna('unknown')
    sample['text_len'] = sample['text'].str.len()
    sample = sample.drop(columns=['text'])
    binary = pd.read_csv(os.path.join(outputs_dir, bin_sub, 'merged.csv')).drop_duplicates('id', keep='first')
    binary['llm_yes'] = (binary['answer'].str.lower() == 'yes').astype(int)
    pyn = pd.read_csv(os.path.join(outputs_dir, pyn_sub, 'merged.csv')).drop_duplicates('id', keep='first')
    d = sample.merge(binary[['id', 'llm_yes']], on='id', how='left')
    d = d.merge(pyn[['id', 'score']], on='id', how='left').rename(columns={'score': 'pyn_score'})
    d = d.dropna(subset=['llm_yes', 'pyn_score']).copy()
    d['llm_yes'] = d['llm_yes'].astype(int)
    d['llm_label'] = d['llm_yes'].map({1: 'yes', 0: 'no'})
    return d


def ipw_estimate(cal, target, num):
    features = CAT_PYN + num
    X = pd.concat([cal[features], target[features]], ignore_index=True)
    for c in CAT_PYN:
        X[c] = X[c].astype(str).astype('category')
    z = np.r_[np.zeros(len(cal)), np.ones(len(target))]
    p = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, z):
        clf = LGBMClassifier(random_state=42, verbose=-1).fit(X.iloc[tr], z[tr])
        p[te] = clf.predict_proba(X.iloc[te])[:, 1]
    p = p[:len(cal)]
    w = p / np.maximum(1 - p, 1e-10)
    return float(np.clip(np.average(cal['law_crime'].values, weights=w), 0, 1))


def fit_predict(cal, allx, num, seed=42):
    """Fit isotonic + both MCGrad variants on cal; return predictions on allx."""
    cal = cal.copy()
    allx = allx.copy()
    # Calibrated-label initialisation, as in cap_analysis/opus/run_cap_opus.py.
    init = cal.groupby('llm_label')['law_crime'].mean().clip(1e-4, 1 - 1e-4).to_dict()
    cal['binary_init'] = cal['llm_label'].map(init)
    allx['binary_init'] = allx['llm_label'].map(init)
    mb = mcgrad_methods.MCGrad(random_state=seed).fit(
        cal, 'binary_init', 'law_crime',
        categorical_feature_column_names=CAT_BIN, numerical_feature_column_names=num)
    mp = mcgrad_methods.MCGrad(random_state=seed).fit(
        cal, 'pyn_score', 'law_crime',
        categorical_feature_column_names=CAT_PYN, numerical_feature_column_names=num)
    iso = mcgrad_methods.IsotonicRegression().fit(cal, 'pyn_score', 'law_crime')
    out = pd.DataFrame(index=allx.index)
    out['MC_bin'] = mb.predict(allx, 'binary_init', categorical_feature_column_names=CAT_BIN,
                               numerical_feature_column_names=num)
    out['MC_score'] = mp.predict(allx, 'pyn_score', categorical_feature_column_names=CAT_PYN,
                                 numerical_feature_column_names=num)
    out['Isotonic'] = iso.predict(allx, 'pyn_score')
    return out


def rg_params(cal):
    y, p = cal['law_crime'].astype(int), cal['llm_yes'].astype(int)
    return ((p == 1) & (y == 1)).sum() / y.sum(), ((p == 1) & (y == 0)).sum() / (1 - y).sum()


def targets(data, test_pre, cutoff):
    post = data[data['year'] >= cutoff]
    pre = data[data['year'] < cutoff]
    t = {}
    t[f'ID pre-{cutoff} holdout (ref)'] = test_pre.index
    idp = post[post['subpop'].isin(CAL_SUBPOPS)]
    t[f'ID post pooled ({cutoff}+)'] = idp.index
    for dec in sorted(idp['decade'].unique()):
        lab = f'{max(dec, cutoff)}-{dec + 9}'
        t[f'ID post {lab}'] = idp.index[idp['decade'] == dec]
    for sp in CAL_SUBPOPS:
        for dec in sorted(idp['decade'].unique()):
            ix = idp.index[(idp['subpop'] == sp) & (idp['decade'] == dec)]
            if len(ix) >= 100:
                t[f'{sp} {max(dec, cutoff)}-{dec + 9}'] = ix
    for sp in OOD_SUBPOPS:
        for nm, df in [(f'<{cutoff}', pre), (f'{cutoff}+', post)]:
            ix = df.index[df['subpop'] == sp]
            if len(ix) >= 100:
                t[f'OOD {sp} {nm}'] = ix
    return t


def estimates(data, cal, preds, ix, num, tpr, fpr, do_ipw=True):
    tg = data.loc[ix]
    cc = tg['llm_yes'].mean()
    r = {'n': len(ix), 'True': tg['law_crime'].mean(), 'CC': cc,
         'RG': float(np.clip((cc - fpr) / (tpr - fpr), 0, 1))}
    if do_ipw:
        r['IPW'] = ipw_estimate(cal, tg, num)
    for m in ['Isotonic', 'MC_bin', 'MC_score']:
        r[m] = preds.loc[ix, m].mean()
    return r


def boot_rep(b, data, cal, tgts, num):
    rng = np.random.default_rng(1000 + b)
    # resample calibration within sub-population
    cb = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                    for _, g in cal.groupby('subpop')])
    cb = cb.reset_index(drop=True)
    preds = fit_predict(cb, data, num, seed=42)
    out = {}
    for name, ix in tgts.items():
        bi = rng.choice(np.asarray(ix), len(ix), replace=True)
        tp = data.loc[bi, 'law_crime'].mean()
        out[name] = {m: (preds.loc[bi, m].mean() - tp) * 100 for m in ['Isotonic', 'MC_bin', 'MC_score']}
    return out


def drift_table(data, cutoff):
    """P(Y=1 | sub-population, LLM binary answer) and P(Y=1 | sub-pop, P(Y/N) bin) pre vs post."""
    rows = []
    d = data[data['subpop'].isin(CAL_SUBPOPS + OOD_SUBPOPS)].copy()
    d['period'] = np.where(d['year'] < cutoff, 'pre', 'post')
    for sp in CAL_SUBPOPS + OOD_SUBPOPS:
        for ans in [1, 0]:
            g = d[(d['subpop'] == sp) & (d['llm_yes'] == ans)]
            a = g[g['period'] == 'pre']['law_crime']
            b = g[g['period'] == 'post']['law_crime']
            if len(a) < 30 or len(b) < 30:
                continue
            _, p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
            rows.append({'subpop': sp, 'llm': 'yes' if ans else 'no',
                         'n_pre': len(a), 'P(Y|.)_pre': a.mean(), 'n_post': len(b),
                         'P(Y|.)_post': b.mean(), 'fisher_p': p})
    return pd.DataFrame(rows)


def drift_lr_test(data, cutoff):
    """Likelihood-ratio test: does a per-sub-population post-cutoff indicator improve an
    (unpenalized) logistic model of Y given sub-population x (LLM yes/no, logit P(Y/N))?
    ID sub-populations only. df = 4."""
    from scipy.stats import chi2
    from sklearn.linear_model import LogisticRegression
    d = data[data['subpop'].isin(CAL_SUBPOPS)].copy()
    lg = np.log(np.clip(d['pyn_score'], 1e-4, 1 - 1e-4) / (1 - np.clip(d['pyn_score'], 1e-4, 1 - 1e-4)))
    post = (d['year'] >= cutoff).astype(float).values
    S = pd.get_dummies(d['subpop']).astype(float).values
    X0 = np.column_stack([S, S * d['llm_yes'].values[:, None], S * lg.values[:, None]])
    X1 = np.column_stack([X0, S * post[:, None]])
    y = d['law_crime'].values

    def ll(X):
        m = LogisticRegression(C=1e8, fit_intercept=False, max_iter=5000).fit(X, y)
        p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), m.coef_[0]
    l0, _ = ll(X0)
    l1, c1 = ll(X1)
    lr = 2 * (l1 - l0)
    names = sorted(d['subpop'].unique())
    return {'LR': lr, 'df': 4, 'p': float(chi2.sf(lr, 4)),
            'post_logodds_by_subpop': dict(zip(names, map(float, c1[-4:])))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outputs-dir', default=os.path.join(REPO, 'cap_analysis/data/inference_output'))
    ap.add_argument('--binary-subdir', default='opus-4-6-api-binary')
    ap.add_argument('--pyn-subdir', default='opus-4-6-api-pyn')
    ap.add_argument('--cutoff', type=int, default=2005)
    ap.add_argument('--boot', type=int, default=100)
    ap.add_argument('--n-jobs', type=int, default=-1)
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'temporal_cap'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200)

    data = load(a.outputs_dir, a.binary_subdir, a.pyn_subdir)
    print(f'Merged n={len(data):,}')

    # --- descriptive tables
    cnt = pd.crosstab(data['subpop'], data['decade'], margins=True)
    prev = data.groupby(['subpop', 'decade'])['law_crime'].mean().unstack().mul(100).round(1)
    cnt.to_csv(os.path.join(a.out, 'counts_subpop_decade.csv'))
    prev.to_csv(os.path.join(a.out, 'prevalence_subpop_decade.csv'))
    print('\nCounts by subpop x decade\n', cnt, '\n\nPrevalence (%) by subpop x decade\n', prev)
    sp = data.assign(period=np.where(data['year'] < a.cutoff, f'<{a.cutoff}', f'{a.cutoff}+'))
    split_tab = sp.groupby(['subpop', 'period'])['law_crime'].agg(n='size', prev='mean').unstack()
    print(f'\nSplit at {a.cutoff}\n', split_tab.round(3))

    # --- calibration / reference split (pre-cutoff, 67/33 per subpop)
    pre = data[(data['year'] < a.cutoff) & data['subpop'].isin(CAL_SUBPOPS)]
    cal_parts, test_parts = [], []
    for s in CAL_SUBPOPS:
        sub = pre[pre['subpop'] == s]
        c, t = train_test_split(sub, test_size=0.33, random_state=42, stratify=sub['law_crime'])
        cal_parts.append(c)
        test_parts.append(t)
    cal = pd.concat(cal_parts).copy()
    test_pre = pd.concat(test_parts)
    print(f'\nCal n={len(cal):,}  pre-holdout n={len(test_pre):,}')
    tgts = targets(data, test_pre, a.cutoff)
    tpr, fpr = rg_params(cal)
    print(f'Cal TPR={tpr:.3f} FPR={fpr:.3f}')

    all_res = {}
    for spec, num in SPECS.items():
        t0 = time.time()
        preds = fit_predict(cal, data, num)
        rows = {}
        for name, ix in tgts.items():
            rows[name] = estimates(data, cal, preds, ix, num, tpr, fpr)
        res = pd.DataFrame(rows).T
        err = res[['n', 'True']].copy()
        err['True'] = err['True'] * 100
        for m in METHODS:
            err[m] = (res[m] - res['True']) * 100
        print(f'\n=== Spec {spec} (NUM={num}) signed error, pp  [{time.time() - t0:.0f}s]')
        print(err.round(2).to_string())
        err.to_csv(os.path.join(a.out, f'errors_{spec}_cut{a.cutoff}.csv'))
        all_res[spec] = err

        if a.boot > 0:
            t0 = time.time()
            reps = Parallel(n_jobs=a.n_jobs)(
                delayed(boot_rep)(b, data, cal, tgts, num) for b in range(a.boot))
            ci = {}
            for name in tgts:
                for m in ['Isotonic', 'MC_bin', 'MC_score']:
                    v = np.array([r[name][m] for r in reps])
                    ci[(name, m)] = f'[{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]'
            ci = pd.Series(ci).unstack()
            ci.to_csv(os.path.join(a.out, f'boot95_{spec}_cut{a.cutoff}.csv'))
            print(f'\n--- {spec}: 95% bootstrap intervals of signed error (pp), {a.boot} reps '
                  f'[{time.time() - t0:.0f}s]')
            print(ci.loc[list(tgts)].to_string())

    # --- concept drift diagnostics
    dt = drift_table(data, a.cutoff)
    dt.to_csv(os.path.join(a.out, f'drift_cells_cut{a.cutoff}.csv'), index=False)
    print('\nP(law_crime | subpop, LLM answer) pre vs post\n', dt.round(3).to_string())
    try:
        lr = drift_lr_test(data, a.cutoff)
        print('\nLR test for post-period shift in P(Y | subpop, LLM yes/no, logit P(Y/N)):', json.dumps(lr, indent=1))
        json.dump(lr, open(os.path.join(a.out, f'drift_lrtest_cut{a.cutoff}.json'), 'w'), indent=1)
    except Exception as e:  # statsmodels missing or singular fit
        print('LR test skipped:', repr(e))


if __name__ == '__main__':
    main()
