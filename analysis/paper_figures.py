"""Standalone paper figures, generated with the repository's existing Matplotlib dependency."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'build/paper-matplotlib'
os.environ['MPLCONFIGDIR'] = str(CACHE)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analysis.paper_data import NAMES, PANEL

INK, TEAL, RED, GRAY = '#243247', '#00796f', '#bd4c3d', '#a6adb5'


def configure():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#cad0d5',
                         'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'frame-mosaic-paper', 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white'})


def save(fig, out, name):
    fig.tight_layout(pad=1.8)
    for ext in ('svg', 'png', 'pdf'):
        metadata = {'Creator': 'Frame Mosaic offline analysis'}
        if ext == 'pdf':
            metadata.update(CreationDate=None, ModDate=None)
        elif ext == 'svg':
            metadata['Date'] = None
        fig.savefig(out / f'{name}.{ext}', dpi=220, bbox_inches='tight', metadata=metadata)
        if ext == 'svg':
            path = out / f'{name}.{ext}'
            path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',
                            encoding='utf-8', newline='\n')
    plt.close(fig)


def paired_plot(ax, names, a, b, maximum, labels):
    y = np.arange(len(names))
    ax.hlines(y, a, b, color='#b3bdc4', lw=2)
    ax.scatter(a, y, c=RED, s=48, label=labels[0], zorder=3)
    ax.scatter(b, y, c=TEAL, s=48, label=labels[1], zorder=4)
    ax.set_yticks(y, [NAMES.get(m, m) for m in names])
    ax.invert_yaxis()
    ax.set_xlim(-maximum*.02, maximum*1.10)
    ax.grid(axis='x', alpha=.15)
    for yy, aa, bb in zip(y, a, b):
        ax.text(maximum*1.03, yy, f'{aa} / {bb}', va='center', fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.14), ncol=2, frameon=False)


def build_figures(d, out):
    out.mkdir(parents=True, exist_ok=True)
    configure()
    fmt = d['formats']
    order = sorted(fmt, key=lambda m: fmt[m]['b']-fmt[m]['a'], reverse=True)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    y = np.arange(len(order))
    validity = [fmt[m]['rescued_invalid']-fmt[m]['lost_invalid'] for m in order]
    valid = [fmt[m]['valid_gain']-fmt[m]['valid_loss'] for m in order]
    ax.barh(y-.16, validity, height=.29, color=RED, label='Net transitions involving invalid output / cutoffs')
    ax.barh(y+.16, valid, height=.29, color=TEAL, label='Net gains among answers valid in both formats')
    ax.set_yticks(y, [NAMES.get(m, m) for m in order]); ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=.8); ax.grid(axis='x', alpha=.15)
    ax.set_xlabel('Change in correct answers: object minus integer (150 calls per format)')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    save(fig, out, '01_format_decomposition')

    l = d['layout']['h1_right_edge_labels_on']
    order = [m for m in PANEL if m in l]
    fig, ax = plt.subplots(figsize=(9, 5))
    paired_plot(ax, order, [l[m]['a_correct'] for m in order], [l[m]['b_correct'] for m in order], 24,
                ['No borders', 'Borders'])
    ax.set_xlabel('Correct on 24 right-edge scenes with frame labels')
    save(fig, out, '02_layout_borders')

    c = d['confirm']['model_details']
    order = sorted(c, key=lambda m: -c[m]['correct'])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.array([c[m]['correct'] for m in order]); lure = np.array([c[m]['lure'] for m in order])
    y = np.arange(len(order))
    ax.barh(y, x, color=TEAL, label='Correct colour')
    ax.barh(y, lure, left=x, color=RED, label='Misleading label chosen')
    ax.barh(y, 216-x-lure, left=x+lure, color='#dde1e4', label='Other / invalid / cutoff')
    ax.set_yticks(y, [NAMES[m] for m in order]); ax.invert_yaxis()
    ax.set_xlim(0, 247)
    for yy, xx, ll in zip(y, x, lure):
        ax.text(220, yy, f'{xx} / {ll}', va='center', fontsize=9)
    ax.axvline(24, color=INK, linestyle=':', lw=1)
    ax.set_xlabel('Responses out of 216; dotted line = 24 correct under uniform guessing')
    ax.legend(loc='upper center', bbox_to_anchor=(.48, 1.14), ncol=3, frameon=False, fontsize=9)
    save(fig, out, '03_misleading_labels')

    fig, ax = plt.subplots(figsize=(9, 5))
    paired_plot(ax, order, [c[m]['gap4']['a'] for m in order], [c[m]['gap4']['b'] for m in order], 72,
                ['No colour-code labels', 'Misleading colour-code labels'])
    ax.set_xlabel('Correct on the same 72 colour scenes at gap 4 (CIEDE2000)')
    save(fig, out, '04_paired_label_penalty')

    h = d['hard']; order = sorted(h['totals'], key=lambda m: -h['totals'][m])
    cols = ['hex_lookalike', 'fill_hex', 'fill_hex_stroop', 'ball_hex', 'white_jnd']
    totals = np.array([[sum(h['accuracy'][m][p].values()) for p in cols] for m in order])
    denominators = np.array([90, 90, 90, 90, 72])
    fig, ax = plt.subplots(figsize=(10, 5.3))
    im = ax.imshow(totals / denominators * 100, vmin=0, vmax=100, cmap='YlGnBu', aspect='auto')
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xticks(range(5), ['Read similar\nhex codes', 'Match colour\nto hex code', 'Match colour +\nmisleading labels', 'Find coloured\nball', 'Find pure\nwhite'])
    for i in range(len(order)):
        for j in range(5):
            ax.text(j, i, f'{totals[i,j]}/{denominators[j]}', ha='center', va='center',
                    color='white' if totals[i,j]/denominators[j] > .6 else INK)
    fig.colorbar(im, ax=ax, label='Correct (%)', fraction=.035, pad=.03)
    save(fig, out, '05_hard_probe_profile')

    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    models = [m for m in PANEL if m in d['layout']['models']]
    for ax, m in zip(axes.flat, models):
        for lab, bd, color, style, label in [(0, 0, GRAY, ':', 'Neither'), (1, 0, RED, '--', 'Labels'),
                                           (0, 1, '#bd963b', '-.', 'Borders'), (1, 1, TEAL, '-', 'Both')]:
            vv = d['layout']['by_size'][m][f'ts{lab}bd{bd}']
            ax.plot([16,25,36,49,64], [vv.get(n, vv.get(str(n)))/30*100 for n in [16,25,36,49,64]],
                    style, color=color, marker='o', ms=3, label=label)
        ax.set_title(NAMES[m], fontsize=10); ax.set_ylim(0, 105); ax.grid(alpha=.15)
        ax.set_xticks([16,36,64]); ax.set_xlabel('Frames')
    axes[0,0].set_ylabel('Correct (%)'); axes[1,0].set_ylabel('Correct (%)')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', bbox_to_anchor=(.53, 1.04), frameon=False)
    save(fig, out, '06_grid_size')

    fig, ax = plt.subplots(figsize=(9, 5.4))
    order = sorted(PANEL, key=lambda m: d['repeat'][m]['answers_changed'])
    ax.barh(range(len(order)), [d['repeat'][m]['answers_changed'] for m in order], color=INK)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order]); ax.invert_yaxis()
    for i, m in enumerate(order):
        ax.text(d['repeat'][m]['answers_changed']+.4, i, str(d['repeat'][m]['answers_changed']), va='center')
    ax.set_xlim(0,30); ax.set_xlabel('Decoded answers that changed between two runs (150 paired calls)')
    ax.grid(axis='x', alpha=.15)
    save(fig, out, '07_repeat_changes')

    # Denominators are the scenes answered correctly without colour-code overlays.
    transitions = d['confirm']['label_transitions']
    order = sorted(transitions, key=lambda m: transitions[m]['de04']['override_rate'])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    rates = [transitions[m]['de04']['override_rate']*100 for m in order]
    ax.barh(range(len(order)), rates, color=RED)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order]); ax.invert_yaxis()
    for i,m in enumerate(order):
        v=transitions[m]['de04']
        ax.text(103, i, f"{v['correct_to_lure']}/{v['plain_correct']}", va='center', fontsize=10)
    ax.set_xlim(0,117); ax.set_xticks([0,25,50,75,100]); ax.grid(axis='x',alpha=.15)
    ax.set_xlabel('Correct without labels → misleading box with labels (%)')
    save(fig, out, '08_override_on_solved_scenes')

    levels=['de12','de06','de03','de01','de005']
    fig,axes=plt.subplots(2,2,figsize=(8,4.7),sharex=True,sharey=True)
    for ax,m in zip(axes.flat,['opus55','sonnet55','haiku55','kimi']):
        vv=[d['hard']['label_transitions'][m][lv] for lv in levels]
        override=np.array([v['correct_to_lure'] for v in vv])
        after_failure=np.array([v['noncorrect_to_lure'] for v in vv])
        ax.bar(range(5),override,color=RED,label='Lure after plain correct')
        ax.bar(range(5),after_failure,bottom=override,color='#a6adb5',label='Lure after plain noncorrect')
        ax.plot(range(5),[v['plain_correct'] for v in vv],color=TEAL,marker='o',lw=2,label='Correct without labels')
        ax.set_title(NAMES[m]); ax.set_ylim(0,19); ax.set_yticks([0,6,12,18]); ax.grid(axis='y',alpha=.15)
        ax.set_xticks(range(5),['12','6','3','1','0.5']); ax.set_xlabel('Nominal colour gap (harder →)')
        ax.tick_params(axis='x',labelbottom=True)
    axes[0,0].set_ylabel('Responses /18'); axes[1,0].set_ylabel('Responses /18')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.04),ncol=3,frameon=False,fontsize=9)
    save(fig,out,'09_hard_label_transitions')

    # Matplotlib's generated font index can include machine-specific absolute paths.
    # Only remove this module's own cache files; raw data and other build folders are untouched.
    for p in CACHE.glob('fontlist-v*.json'):
        p.unlink()
