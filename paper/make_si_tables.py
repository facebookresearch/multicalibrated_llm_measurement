# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Print the numbers behind the SI tables from the stored analysis outputs.

Reads paper/images/*.json and results/*; writes results/si_tables.md.
Usage (repo root): python paper/make_si_tables.py
"""
import json
import os

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
IMG, RES = os.path.join(ROOT, 'paper', 'images'), os.path.join(ROOT, 'results')
D = os.path.join(ROOT, 'cap_analysis', 'data')
IO = os.path.join(D, 'inference_output')


def jload(*p):
    with open(os.path.join(*p)) as fh:
        return json.load(fh)


def pt(x):
    return f'{x:+.1f}'


def iv(lo, hi):
    return f'[{lo:+.1f}, {hi:+.1f}]'


out = []
ipw = jload(IMG, 'ipw_trimmed.json')

# Table S2 (ACS) and S2 (CAP): point [95% interval]; IPW = trimmed at the 99.9th percentile.
for tab, app, cols in [('S2', 'acs', None),
                       ('S3', 'cap', ['CC', 'RG', 'SLD', 'IPW', 'Iso', 'MC (binary)', 'MC (scores)'])]:
    s = jload(IMG, f'{app}_bootstrap.json')['summary']
    cols = cols or [c for c in next(iter(s.values())) if c not in ('true', 'Raw')]
    out += [f'## Table {tab} ({app.upper()}): signed error, pp [95% interval]', '',
            '| Scenario | True | ' + ' | '.join(cols) + ' | IPW (trimmed) |',
            '|---|---|' + '---|' * (len(cols) + 1)]
    for sc, v in s.items():
        t = ipw[app][sc]
        true = v.get('true', float('nan'))
        cells = [f"{pt(v[c]['point'])} {iv(v[c]['ci_low'], v[c]['ci_high'])}" for c in cols]
        cells.append(f"{pt(t['point'])} {iv(t['ci_low'], t['ci_high'])}")
        out.append(f'| {sc} | {true:.1f} | ' + ' | '.join(cells) + ' |')
    out.append('')

# Table S1 (Llama 3.3 70B)
lb, lv = jload(IMG, 'llama_biases.json'), jload(IMG, 'llama_label_variant.json')['errors_pp']
out += ['## Table S1 (Llama 3.3 70B): signed error, pp', '',
        '| Scenario | True | CC | RG | SLD | IPW | Iso. | MC (label) | MC (score) |', '|---|' * 1 + '---|' * 8]
for sc, v in lb.items():
    w = lv[sc]
    out.append(f"| {sc} | {v['True']:.1f}% | {pt(w['CC(label)'])} | " + ' | '.join(
        pt(v[k]) for k in ['RG', 'SLD', 'IPW', 'Iso']) + f" | {pt(w['MC(label)'])} | {pt(w['MC(score clipped)'])} |")
out.append('')

# Table S5: calibration error before -> after (CAP Opus, Llama)
out += ['## Table S5: ECCE / MCE before -> after (x100; sigma)', '']
for lab, c in [('Opus', jload(IMG, 'cap_calibration.json'))]:
    for key, sets in c.items():
        if not isinstance(sets, dict):
            continue
        for es, v in sets.items():
            if not (isinstance(v, dict) and 'pre' in v):
                continue
            pre, post = v['pre'], v['post']
            out.append(f"| {lab} {key} | {es} | {pre['ecce']*100:.2f} -> {post['ecce']*100:.2f} | "
                       f"{pre['ecce_sigma']:.1f} -> {post['ecce_sigma']:.1f} | "
                       f"{pre['mce']*100:.2f} -> {post['mce']*100:.2f} | "
                       f"{pre['mce_sigma']:.1f} -> {post['mce_sigma']:.1f} |")
out.append('')

# S6: discrimination of the Opus classifications
s = pd.read_csv(os.path.join(D, 'opus_30k_sample.csv'), usecols=['id', 'law_crime', 'language', 'subpop'])


def load(b_, p_):
    bb = pd.read_csv(os.path.join(IO, b_, 'merged.csv')).drop_duplicates('id')
    pp = pd.read_csv(os.path.join(IO, p_, 'merged.csv')).drop_duplicates('id')
    d = s.merge(bb[['id', 'answer']], on='id').merge(pp[['id', 'score']], on='id')
    d['yes'] = d.answer.str.lower().eq('yes').astype(int)
    return d


d = load('opus-4-6-api-binary', 'opus-4-6-api-pyn')
ID = ['Denmark_parliamentary_question', 'Spain_parliamentary_question', 'United States_bill', 'Belgium_newspaper']
idd = d[d.subpop.isin(ID)]
pl = d.groupby('language')[['law_crime', 'score']].apply(lambda g: roc_auc_score(g.law_crime, g.score))
out += ['## S6: discrimination', '',
        f"n={len(d)}; label AUC in-dist {roc_auc_score(idd.law_crime, idd.yes):.3f}, "
        f"all {roc_auc_score(d.law_crime, d.yes):.3f}; score AUC in-dist "
        f"{roc_auc_score(idd.law_crime, idd.score):.3f}, all {roc_auc_score(d.law_crime, d.score):.3f} "
        f"(per language {pl.min():.3f}-{pl.max():.3f}); accuracy {(d.yes == d.law_crime).mean():.3f}; "
        f"{d.score.nunique()} unique scores; mean score positives {d[d.law_crime == 1].score.mean():.2f}, "
        f"negatives {d[d.law_crime == 0].score.mean():.2f}", '']

# Table S4: ReadMe (from results/readme_baseline.txt, written by `make readme`)
rm = os.path.join(RES, 'readme_baseline.txt')
if os.path.exists(rm):
    txt = open(rm).read()
    i = txt.find('PREVALENCE ESTIMATION BIAS')
    out += ['## Table S4: ReadMe (column ReadMe)', '', '```', txt[i:txt.find('ReadMe per-run std', i)].strip(), '```', '']

# Table S6: learning curve (written by make_figure_learning_curve.py)
lc = pd.read_csv(os.path.join(RES, 'learning_curve_summary.csv'))
out += ['## Table S6: learning curve, mean |error| (pp)', '',
        lc.pivot_table(index=['panel', 'method'], columns='n', values='MAE').round(2).to_markdown(), '']

# Table S7 (CAP temporal, decade feature) and S10 (ACS temporal)
ew = pd.read_csv(os.path.join(RES, 'temporal_cap', 'errors_with_decade_cut2005.csv'), index_col=0)
bw = pd.read_csv(os.path.join(RES, 'temporal_cap', 'boot95_with_decade_cut2005.csv'), index_col=0)
out += ['## Table S7: CAP temporal (calibrated before 2005)', '',
        '| Target | n | True | CC | RG | IPW | Iso. | MC (label) | MC (score) |', '|---|---|---|---|---|---|---|---|---|']
for idx, r in ew.iterrows():
    cells = [pt(r[k]) for k in ['CC', 'RG', 'IPW']]
    cells += [f"{pt(r[k])} {bw.loc[idx, k] if idx in bw.index else ''}".strip()
              for k in ['Isotonic', 'MC_bin', 'MC_score']]
    out.append(f"| {idx} | {int(r.n):,} | {r['True']:.1f}% | " + ' | '.join(cells) + ' |')
e = pd.read_csv(os.path.join(RES, 'temporal_acs', 'errors_paper.csv'))
out += ['', '## Table S8: ACS temporal', '', '| Year | States | True | CC | RG | IPW | Iso. | MCGrad |',
        '|---|---|---|---|---|---|---|---|']
for _, r in e.iterrows():
    out.append(f"| {r.year} | {r.states} | {r['True']:.1f}% | " +
               ' | '.join(pt(r[k]) for k in ['CC', 'RG', 'IPW', 'Isotonic', 'MCGrad']) + ' |')
out.append('')

# S11: fine-tuned XLM-R
fs = jload(RES, 'xlmr', 'finetune_summary.json')
x = jload(RES, 'xlmr', 'cap_bootstrap.json')['summary']
cols = ['CC', 'RG', 'SLD', 'IPW', 'Iso', 'MC (binary)', 'MC (scores)']
out += ['## S11 / Table S9: fine-tuned XLM-R', '',
        f"AUC {fs['overall_auc']:.3f}, accuracy {fs['overall_acc']:.3f}; AUC by sub-population: " +
        ', '.join(f"{k} {v['auc']:.2f}" for k, v in fs['by_subpop'].items()), '',
        '| Scenario | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]
for sc, v in x.items():
    out.append(f'| {sc} | ' + ' | '.join(f"{pt(v[c]['point'])} {iv(v[c]['ci_low'], v[c]['ci_high'])}"
                                       for c in cols) + ' |')

with open(os.path.join(RES, 'si_tables.md'), 'w') as fh:
    fh.write('\n'.join(out) + '\n')
print('\n'.join(out))
