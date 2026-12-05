"""Plot Section 3.5 figures from eval_phase1_encoder_35.py CSVs.

Outputs:
  E:\\论文\\3.5 Regression Head Evaluation\\3.8.png  (per-label R2 bar chart)
  E:\\论文\\3.5 Regression Head Evaluation\\3.9.png (latent std histogram)
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PERLABEL = r'E:\ours4(tqc2)\proj512_100ep_rerun_eval_perlabel.csv'
LATENTSTD = r'E:\ours4(tqc2)\proj512_100ep_rerun_eval_latentstd.csv'
OUT_DIR = r'E:\论文\3.5 Regression Head Evaluation'

COLORS = {'sensor': '#4C72B0', 'gap': '#C44E52', 'LAC': '#DD8452'}

# --- Figure 3.9: per-label R2 bar chart ---
labels, groups, r2 = [], [], []
with open(PERLABEL) as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        labels.append(row[0])
        groups.append(row[1])
        r2.append(float(row[2]))

# short x labels: s0..s10, gap, L0..L11
short = []
for lb in labels:
    if lb.startswith('sensor'):
        short.append('s' + lb.split('_')[1])
    elif lb == 'gap':
        short.append('gap')
    else:
        short.append('L' + lb.split('_')[1])

fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=300)
x = np.arange(len(labels))
bars = ax.bar(x, r2, color=[COLORS[g] for g in groups], width=0.7)
macro = np.mean(r2)
ax.axhline(macro, color='#555555', linestyle='--', linewidth=0.9)
ax.text(len(labels) - 0.5, macro + 0.02, f'macro {macro:.3f}',
        ha='right', va='bottom', fontsize=8, color='#555555')

ax.set_xticks(x)
ax.set_xticklabels(short, rotation=45, ha='right', fontsize=7)
ax.set_ylabel('R$^2$')
ax.set_ylim(0, 1.05)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

from matplotlib.patches import Patch
legend = [Patch(facecolor=COLORS['sensor'], label='Track-border distance (11)'),
          Patch(facecolor=COLORS['gap'], label='Lateral gap (1)'),
          Patch(facecolor=COLORS['LAC'], label='Look-ahead curvature (12)')]
ax.legend(handles=legend, frameon=False, fontsize=8, loc='upper center',
          bbox_to_anchor=(0.5, 1.14), ncol=3)

fig.tight_layout(rect=[0, 0, 1, 0.86])
fig.savefig(OUT_DIR + r'\3.8.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'Saved {OUT_DIR}\\3.8.png  (macro R2 = {macro:.4f})')

# --- Figure 3.10: latent std histogram ---
stds = []
with open(LATENTSTD) as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        stds.append(float(row[1]))
stds = np.array(stds)

fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=300)
ax.hist(stds, bins=30, color='#4C72B0', edgecolor='white', linewidth=0.5)
mean = stds.mean()
ax.axvline(mean, color='#C44E52', linestyle='--', linewidth=1.0)
ax.text(mean + 0.01, ax.get_ylim()[1] * 0.9, f'mean {mean:.3f}',
        ha='left', va='top', fontsize=8, color='#C44E52')

ax.set_xlabel('Per-dimension latent standard deviation')
ax.set_ylabel('Number of dimensions')
ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_DIR + r'\3.9.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'Saved {OUT_DIR}\\3.9.png  (mean std = {mean:.4f}, dims = {len(stds)})')
