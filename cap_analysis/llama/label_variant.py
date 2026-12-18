# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""MCGrad on the Llama 3.3 70B Yes/No label (SI Section S2, Table S1).

Runs run_llama.py (splits, scenarios, baselines) and adds MCGrad on the generated
Yes/No label, initialised at the calibration-sample frequency of the positive class
given the label (as for Claude Opus, SI Section S1.7), and MCGrad on scores clipped
to [0.01, 0.99]. Writes paper/images/llama_label_variant.json.

Usage (repo root): python cap_analysis/llama/label_variant.py
"""
import json
import os
import runpy

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
g = runpy.run_path(os.path.join(HERE, 'run_llama.py'), run_name='run_llama')
from mcgrad import methods as mm

data_dir = g['DATA_DIR']
tok = pd.read_csv(os.path.join(data_dir, os.environ.get('LLAMA_SCORES', 'inference_output/llama-70b/full_scores.csv')))
tok_map = dict(zip(tok['id'], tok['token'].astype(str).str.strip().str.lower()))
CAT, NUM, LABEL = g['CAT_FEATS'], g['NUM_FEATS'], g['LABEL']
cal = g['cal_df'].copy()


def add(df):
    df = df.copy()
    df['llm_label'] = df['id'].map(tok_map).where(lambda s: s.isin(['yes', 'no']), 'other')
    df['score_clip'] = df['llm_score'].clip(0.01, 0.99)
    return df


cal = add(cal)
init = cal.groupby('llm_label')[LABEL].mean().clip(1e-4, 1 - 1e-4).to_dict()
cal['label_init'] = cal['llm_label'].map(init)
mc_lab = mm.MCGrad().fit(cal, 'label_init', LABEL, categorical_feature_column_names=CAT + ['llm_label'],
                         numerical_feature_column_names=NUM)
mc_clip = mm.MCGrad().fit(cal, 'score_clip', LABEL, categorical_feature_column_names=CAT,
                          numerical_feature_column_names=NUM)
iso_lab = cal.groupby('llm_label')[LABEL].mean()  # = label-only recalibration
out = {'p_y_given_label': init, 'label_counts_cal': cal['llm_label'].value_counts().to_dict(),
       'rounds': {'MC(label)': len(mc_lab.mr), 'MC(score clipped)': len(mc_clip.mr)}, 'errors_pp': {}}
for name, t in g['scenarios'].items():
    t = add(t)
    t['label_init'] = t['llm_label'].map(init)
    tp = t[LABEL].mean()
    out['errors_pp'][name] = {
        'True': tp * 100,
        'CC(label)': ((t['llm_label'] == 'yes').mean() - tp) * 100,
        'Label-only': (t['label_init'].mean() - tp) * 100,
        'MC(label)': (mc_lab.predict(t, 'label_init', categorical_feature_column_names=CAT + ['llm_label'],
                                     numerical_feature_column_names=NUM).mean() - tp) * 100,
        'MC(score clipped)': (mc_clip.predict(t, 'score_clip', categorical_feature_column_names=CAT,
                                              numerical_feature_column_names=NUM).mean() - tp) * 100,
    }
print(json.dumps({k: v for k, v in out.items() if k != 'errors_pp'}, indent=1))
for s, e in out['errors_pp'].items():
    print(f"{s:<16}" + '  '.join(f"{k}={v:+.1f}" for k, v in e.items()))
json.dump(out, open(os.path.join(HERE, '..', '..', 'paper', 'images', 'llama_label_variant.json'), 'w'), indent=2)
