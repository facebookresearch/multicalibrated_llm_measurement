# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Build the combined main-text figure (CAP + ACS) from the two bias dumps.

Reads paper/images/cap_biases.json and paper/images/acs_biases.json, written by
cap_analysis/opus/run_cap_opus.py and acs_analysis/run_acs.py respectively, plus
the bootstrap intervals in cap_bootstrap.json and acs_bootstrap.json, trimmed-IPW
results in ipw_trimmed.json, and
draws a 2x2 panel figure: rows are the two applications, columns are the shift
regime. All panels share one y-axis so biases are comparable across panels.

Usage:
    python paper/make_figure_combined.py
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images')

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 10,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 9,
    'legend.fontsize': 7,
    'figure.dpi': 150,
    'font.family': 'sans-serif',
})

DOT_COLOR = '#333333'
MEAN_COLOR = '#333333'
MARKERS = ['o', 's', 'D', '^']

with open(os.path.join(IMG_DIR, 'cap_biases.json')) as f:
    cap = json.load(f)
with open(os.path.join(IMG_DIR, 'acs_biases.json')) as f:
    acs = json.load(f)

# Both MCGrad variants are shown for CAP: multicalibrating
# the Yes/No label (headline) and the elicited probability score.
_RENAME = {'MC\n(binary)': 'MCGrad\n(label)', 'MC\n(scores)': 'MCGrad\n(score)'}
cap['methods'] = [_RENAME.get(m, m) for m in cap['methods']]
cap['within'] = {_RENAME.get(m, m): v for m, v in cap['within'].items()}
cap['ood'] = {_RENAME.get(m, m): v for m, v in cap['ood'].items()}

# IPW is shown with weights trimmed at the 99.9th percentile;
# untrimmed IPW is reported in SI Table S2. Points and intervals come from
# ipw_trimmed.json (written by acs_analysis/ipw_trimmed.py and cap_analysis/opus/ipw_trimmed.py).
with open(os.path.join(IMG_DIR, 'ipw_trimmed.json')) as f:
    ipw_trim = json.load(f)
IPW_LABEL = 'IPW\n(trimmed)'
for data, key, scen_key in [(cap, 'within', lambda sc: sc), (cap, 'ood', lambda sc: sc),
                            (acs, 'within', lambda sc: f'In-Dist|{sc}'),
                            (acs, 'ood', lambda sc: f'OOD|{sc}')]:
    src = ipw_trim['cap'] if data is cap else ipw_trim['acs']
    data[key][IPW_LABEL] = [abs(src[scen_key(sc)]['point']) for sc in data[f'{key}_scenarios']]
    data[key].pop('IPW', None)
for data in (cap, acs):
    data['methods'] = [IPW_LABEL if m == 'IPW' else m for m in data['methods']]

# Bootstrap intervals: map each figure method/scenario to its key in the
# bootstrap summaries (signed-error 95% percentile intervals).
with open(os.path.join(IMG_DIR, 'cap_bootstrap.json')) as f:
    cap_boot = json.load(f)['summary']
with open(os.path.join(IMG_DIR, 'acs_bootstrap.json')) as f:
    acs_boot = json.load(f)['summary']
BOOT_METHOD = {'Classify &\nCount': 'CC', 'Rogan-\nGladen': 'RG', 'IPW': 'IPW',
               'Isotonic\nRegression': 'Iso', 'MCGrad\n(label)': 'MC (binary)',
               'MCGrad\n(score)': 'MC (scores)'}
cap['interval'] = lambda m, key, sc: (ipw_trim['cap'][sc] if m == IPW_LABEL
                                     else cap_boot[sc][BOOT_METHOD[m]])
acs['interval'] = lambda m, key, sc: (
    ipw_trim['acs'][f"{'In-Dist' if key == 'within' else 'OOD'}|{sc}"] if m == IPW_LABEL
    else acs_boot[f"{'In-Dist' if key == 'within' else 'OOD'}|{sc}"][BOOT_METHOD.get(m, 'MCGrad')])
Y_MAX = 21
# Display names: the unshifted ACS target is called 'Baseline', as in the text and CAP.
SC_LABEL = {'Original': 'Baseline'}


def abs_interval(lo, hi):
    """Interval for |error| implied by a signed-error interval [lo, hi]."""
    if lo <= 0 <= hi:
        return 0.0, max(-lo, hi)
    return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))


ROWS = [
    ('CAP: Law & Crime coding (Claude Opus 4.6)', cap),
    ('ACS: employment (logistic regression)', acs),
]
COLS = [('within', 'Within calibration'), ('ood', 'Out-of-distribution')]


def panel(ax, data, key, show_ylabel):
    """Dot plot of |bias| per method, one marker per scenario, mean as a bar."""
    methods = data['methods']
    scenarios = data[f'{key}_scenarios']
    n_sc = len(scenarios)
    for i, method in enumerate(methods):
        biases = data[key][method]
        for j, sc in enumerate(scenarios):
            offset = (j - (n_sc - 1) / 2) * 0.12
            ci = data['interval'](method, key, sc)
            lo, hi = abs_interval(ci['ci_low'], ci['ci_high'])
            ax.plot([i + offset] * 2, [lo, min(hi, Y_MAX)], color=DOT_COLOR,
                    linewidth=0.8, alpha=0.6, zorder=3)
            if hi > Y_MAX:
                # Interval runs off the plot: label its upper bound at the top.
                # Alternate label heights so adjacent scenarios don't overlap.
                ax.text(i + offset, Y_MAX - 0.2 - 1.3 * (j % 2), f'\u2191{hi:.0f}', fontsize=6,
                        ha='center', va='top', color=DOT_COLOR,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
            ax.scatter(i + offset, biases[j],
                       color=DOT_COLOR, marker=MARKERS[j % len(MARKERS)], s=32,
                       zorder=5, edgecolors='white', linewidth=0.5,
                       label=SC_LABEL.get(sc, sc) if i == 0 else None)
        ax.plot([i - 0.3, i + 0.3], [np.mean(biases)] * 2,
                color=MEAN_COLOR, linewidth=2, zorder=4, alpha=0.4)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, fontsize=8)
    ax.axhline(y=0, color='#eeeeee', linewidth=0.5)
    ax.set_ylim(-0.5, Y_MAX)
    if show_ylabel:
        ax.set_ylabel('|Prevalence error| (percentage points)')
    ax.legend(loc='upper left', title='Scenario', title_fontsize=7, framealpha=0.95)


fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), sharey=True)

for r, (row_title, data) in enumerate(ROWS):
    for c, (key, col_title) in enumerate(COLS):
        ax = axes[r][c]
        panel(ax, data, key, show_ylabel=(c == 0))
        # Column titles sit on every row so each panel is self-describing
        # without colliding with the bold row banner above it.
        ax.set_title(col_title, fontsize=9, color='#444444')

fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.subplots_adjust(hspace=0.42)

# Bold row banners, placed above each row of panels.
for r, (row_title, _) in enumerate(ROWS):
    top = axes[r][0].get_position().y1
    fig.text(0.5, top + 0.035, row_title, fontsize=11, fontweight='bold',
             ha='center', va='bottom')
out = os.path.join(IMG_DIR, 'figure_combined_v1.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
print(f"Saved {out}")
