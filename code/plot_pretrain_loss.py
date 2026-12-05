"""Plot Phase-1 pretraining loss curves (train vs val) from the rerun CSV."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CSV_PATH = r'E:\ours4(tqc2)\proj512_100ep_rerun_loss.csv'
OUT_PATH = r'E:\论文\3.4 Pretraining Procedure\3.7.png'

epochs, train, val = [], [], []
with open(CSV_PATH) as f:
    r = csv.reader(f)
    next(r)  # header
    for row in r:
        epochs.append(int(row[0]))
        train.append(float(row[1]))
        val.append(float(row[2]))

fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300)

ax.plot(epochs, train, label='Train', color='#4C72B0', linewidth=1.5)
ax.plot(epochs, val, label='Validation', color='#DD8452', linewidth=1.5)

best_idx = min(range(len(val)), key=lambda i: val[i])
best_ep, best_v = epochs[best_idx], val[best_idx]
ax.plot(best_ep, best_v, marker='o', markersize=3, color='#C44E52',
        markeredgecolor='white', markeredgewidth=0.6, linestyle='none', zorder=5)
ax.annotate(f'Best {best_v:.4f}\n(epoch {best_ep})',
            xy=(best_ep, best_v), xytext=(best_ep - 9, best_v + 0.018),
            fontsize=8, color='#C44E52',
            arrowprops=dict(arrowstyle='-', color='#C44E52', lw=0.7))

ax.set_xlabel('Epoch')
ax.set_ylabel('MSE Loss')
ax.legend(frameon=False, loc='upper right')
ax.grid(True, alpha=0.3, linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=300, bbox_inches='tight')
print(f'Saved {OUT_PATH}')
print(f'Best val {best_v:.4f} at epoch {best_ep}')
