# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Figure S5 and Table S6 (SI Section S9) from results/learning_curve_{cap,acs}.csv.

Writes paper/images/figure_learning_curve.png and results/learning_curve_summary.csv.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
cap = pd.read_csv(os.path.join(RES, 'learning_curve_cap.csv'))
acs = pd.read_csv(os.path.join(RES, 'learning_curve_acs.csv'))
WITHIN = ['Baseline', 'Country shift', 'Doc-type shift']
cap['group'] = np.where(cap['scenario'].isin(WITHIN), 'within', 'ood')
for d in (cap, acs):
    d['abs'] = d['err_pp'].abs()
STY = {'MC(bin) label': ('#257de0', 'o', 'MCGrad (label)'),
       'MCGrad': ('#257de0', 'o', 'MCGrad'),
       'MC(scores)': ('#00b894', 's', 'MCGrad (scores)'),
       'Isotonic': ('#f47230', 'D', 'Isotonic'),
       'RG': ('#9a9a9a', 'v', 'Rogan-Gladen')}
panels = [('CAP: within support', cap, 'within', ['MC(bin) label', 'MC(scores)', 'Isotonic']),
          ('CAP: out of support (Spain media, Belgium TV)', cap, 'ood', ['MC(bin) label', 'MC(scores)', 'Isotonic']),
          ('ACS: within support (age shifts)', acs, 'within', ['MCGrad', 'Isotonic', 'RG']),
          ('ACS: held-out states (age shifts)', acs, 'ood', ['MCGrad', 'Isotonic', 'RG'])]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
rows = []
for ax, (title, df, grp, meths) in zip(axes, panels):
    g = df[df['group'] == grp]
    for m in meths:
        c, mk, lab = STY[m]
        s = g[g['method'] == m].groupby('n')['abs']
        mae, p90 = s.mean(), s.quantile(0.9)
        rows += [dict(panel=title, method=lab, n=n, MAE=round(a, 2), P90=round(b, 2))
                 for n, a, b in zip(mae.index, mae.values, p90.values)]
        ax.plot(mae.index, mae.values, color=c, marker=mk, ms=6, lw=1.2 if m == 'RG' else 2, label=lab,
                markeredgecolor='white', markeredgewidth=0.8, zorder=3)
        ax.plot(p90.index, p90.values, color=c, lw=1, ls='--', alpha=0.8, zorder=2)
    ax.set_xscale('log'); ax.set_title(title, fontsize=9.5)
    ax.set_xlabel('Calibration sample size n (log scale)')
    ax.grid(True, color='#e7e7e7', lw=0.6); ax.set_ylim(bottom=0)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=True, framealpha=0.9, edgecolor='none')
axes[0].set_ylabel('|Prevalence error| (pp)\nsolid: mean, dashed: 90th pct')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'images', 'figure_learning_curve.png'), dpi=200, bbox_inches='tight')
pd.DataFrame(rows).to_csv(os.path.join(RES, 'learning_curve_summary.csv'), index=False)
print(pd.DataFrame(rows).pivot_table(index=['panel', 'method'], columns='n', values='MAE').to_string())
