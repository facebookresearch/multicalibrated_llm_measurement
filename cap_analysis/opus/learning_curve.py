# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Learning curve, CAP application (SI Section S9, Figure S5, Table S6).

Data prep, split, features and scenarios as in run_cap_opus.py. Refits MCGrad on the
Yes/No label (label initialisation, Section S1.7), MCGrad on the elicited scores and
isotonic recalibration on subsamples of the calibration set (stratified by
sub-population; 50 per size; the full set once) and records signed error and the
number of boosting rounds.

Usage (repo root): python cap_analysis/opus/learning_curve.py [--reps 50] [--workers 12]
Writes results/learning_curve_cap.csv.
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA_DIR = os.path.join(REPO, 'cap_analysis', 'data')
OPUS_BINARY = os.environ.get('OPUS_BINARY', 'opus-4-6-api-binary')
OPUS_PYN = os.environ.get('OPUS_PYN', 'opus-4-6-api-pyn')

NS = [250, 500, 1000, 2000, 4000, None]  # None = full calibration set
CAL_SUBPOPS = ['Denmark_parliamentary_question', 'Spain_parliamentary_question',
               'United States_bill', 'Belgium_newspaper']
CAT_BIN = ['country', 'doc_type', 'party', 'llm_label']
CAT_PYN = ['country', 'doc_type', 'party']
NUM = ['decade', 'text_len']
N = 5000
EPS = 1e-3
G = {}  # per-process globals


def prep():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    sample = pd.read_csv(os.path.join(DATA_DIR, 'opus_30k_sample.csv'))
    sample['party'] = sample['party'].fillna('unknown')
    sample['text_len'] = sample['text'].str.len()
    binary = pd.read_csv(os.path.join(DATA_DIR, 'inference_output', OPUS_BINARY, 'merged.csv')
                         ).drop_duplicates(subset='id', keep='first')
    binary['llm_yes'] = (binary['answer'].str.lower() == 'yes').astype(int)
    pyn = pd.read_csv(os.path.join(DATA_DIR, 'inference_output', OPUS_PYN, 'merged.csv'))
    data = sample.merge(binary[['id', 'llm_yes']], on='id', how='left')
    data = data.merge(pyn[['id', 'score']], on='id', how='left')
    data.rename(columns={'score': 'pyn_score'}, inplace=True)
    data = data.dropna(subset=['llm_yes'])
    data['llm_yes'] = data['llm_yes'].astype(int)
    data = data.drop(columns=['text'])

    cal_parts, test_parts = [], []
    for key in CAL_SUBPOPS:
        sub = data[data['subpop'] == key].copy()
        cal, test = train_test_split(sub, test_size=0.33, random_state=42,
                                     stratify=sub['law_crime'])
        cal_parts.append(cal)
        test_parts.append(test)
    cal_df = pd.concat(cal_parts, ignore_index=True).copy()
    test_df = pd.concat(test_parts, ignore_index=True).copy()
    ood_spain = data[data['subpop'] == 'Spain_media'].copy()
    ood_belgium = data[data['subpop'] == 'Belgium_tv_news'].copy()
    for df in [cal_df, test_df, ood_spain, ood_belgium]:
        df['llm_label'] = df['llm_yes'].map({1: 'yes', 0: 'no'})

    def resample(df, col, val, rs=42):
        w = np.where(df[col] == val, 5.0, 1.0)
        w = w / w.sum()
        return df.sample(n=min(N, len(df)), weights=w, replace=True, random_state=rs)

    scenarios = {
        'Baseline': test_df.sample(n=min(N, len(test_df)), replace=True, random_state=42),
        'Country shift': resample(test_df, 'country', 'Belgium'),
        'Doc-type shift': resample(test_df, 'doc_type', 'bill'),
        'Spain media': ood_spain,
        'Belgium TV': ood_belgium,
    }
    return cal_df, scenarios


def init_worker():
    os.environ['OMP_NUM_THREADS'] = '1'
    import logging
    logging.disable(logging.WARNING)
    G['cal'], G['sc'] = prep()


def run_one(args):
    import numpy as np
    import pandas as pd
    from mcgrad import methods as mm
    n, rep = args
    cal_full = G['cal']
    if n is None:
        cal = cal_full.copy()
    else:  # stratified by sub-population, proportional allocation
        rng = np.random.default_rng(1000 * rep + n)
        sizes = cal_full['subpop'].value_counts()
        alloc = (sizes / sizes.sum() * n).round().astype(int)
        parts = [cal_full[cal_full['subpop'] == k].sample(n=int(alloc[k]),
                 random_state=int(rng.integers(1 << 31))) for k in CAL_SUBPOPS]
        cal = pd.concat(parts, ignore_index=True).copy()
    base = cal['law_crime'].mean()
    pmap = cal.groupby('llm_label')['law_crime'].mean().clip(EPS, 1 - EPS)
    pmap = {k: float(pmap.get(k, base)) for k in ['yes', 'no']}
    cal['label_init'] = cal['llm_label'].map(pmap)
    kw_b = dict(categorical_feature_column_names=CAT_BIN, numerical_feature_column_names=NUM)
    kw_p = dict(categorical_feature_column_names=CAT_PYN, numerical_feature_column_names=NUM)
    mc_lab = mm.MCGrad().fit(cal, 'label_init', 'law_crime', **kw_b)
    mc_pyn = mm.MCGrad().fit(cal, 'pyn_score', 'law_crime', **kw_p)
    iso = mm.IsotonicRegression().fit(cal, 'pyn_score', 'law_crime')
    rounds = {'MC(bin) label': len(mc_lab.mr), 'MC(scores)': len(mc_pyn.mr)}
    rows = []
    for name, tgt in G['sc'].items():
        tgt = tgt.copy()
        tgt['label_init'] = tgt['llm_label'].map(pmap)
        tp = tgt['law_crime'].mean()
        est = {
            'CC': tgt['llm_yes'].mean(),
            'Isotonic': iso.predict(tgt, 'pyn_score').mean(),
            'MC(bin) label': mc_lab.predict(tgt, 'label_init', **kw_b).mean(),
            'MC(scores)': mc_pyn.predict(tgt, 'pyn_score', **kw_p).mean(),
            'Label-only': tgt['label_init'].mean(),
        }
        for m, v in est.items():
            rows.append(dict(n=len(cal), n_label=('full' if n is None else n), rep=rep,
                             scenario=name, method=m, err_pp=(v - tp) * 100,
                             rounds=rounds.get(m, np.nan)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(REPO, 'results', 'learning_curve_cap.csv'))
    a = ap.parse_args()
    import multiprocessing as mp
    import pandas as pd
    tasks = [(n, r) for n in NS for r in range(a.reps if n is not None else 1)]
    tasks.sort(key=lambda t: -(t[0] or 10**9))  # big fits first
    t0, rows = time.time(), []
    with mp.get_context('spawn').Pool(a.workers, initializer=init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks)):
            rows += r
            if i % 25 == 0:
                print(f'{i + 1}/{len(tasks)} done, {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).sort_values(['n', 'rep', 'scenario', 'method']).to_csv(a.out, index=False)
    print(f'Wrote {a.out}; total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
