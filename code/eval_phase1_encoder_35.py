"""
Section 3.5 evaluation for the pretrained visual encoder (proj512).

The checkpoint only stores encoder_state (conv + projection head), NOT the
128->24 regression head. This script loads the frozen encoder, refits a small
regression head on the training set (fast; the encoder is NOT retrained), then
exports the two things Section 3.5 needs:

  *_perlabel.csv   : per-label R2 and RMSE for the 24 labels
  *_latentstd.csv  : per-dimension latent std for the 128 latent units

Read-only with respect to the project; writes only new CSV files.

Run:
  D:\\Anaconda\\envs\\p309\\python.exe eval_phase1_encoder_35.py
"""
import os, argparse, csv, numpy as np, torch, torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', default=r'E:\ours4(tqc2)\proj512_100ep_rerun.pth')
parser.add_argument('--data', default=r'E:\ours4(tqc2)\phase1_data')
parser.add_argument('--out', default=r'E:\ours4(tqc2)\proj512_100ep_rerun_eval')
parser.add_argument('--head-epochs', type=int, default=50)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--batch', type=int, default=256)
args = parser.parse_args()

DROP_DIMS = [12, 25]   # out_of_track, rl_point
KEPT_NAMES = ([f'sensor_{i}' for i in range(11)] + ['gap'] +
              [f'LAC_{i}' for i in range(12)])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
print(f"Checkpoint: {args.ckpt}")

# --- Load data (identical to training) ---
print("Loading data from:", args.data)
all_imgs, all_labs = [], []
for f in sorted(os.listdir(args.data)):
    if f.endswith('.npz') and f.startswith('phase1_v2_'):
        d = np.load(os.path.join(args.data, f))
        all_imgs.append(d['images'])
        all_labs.append(d['labels'])

images = np.concatenate(all_imgs, axis=0)
labels = np.concatenate(all_labs, axis=0)
keep = [i for i in range(labels.shape[1]) if i not in DROP_DIMS]
labels = labels[:, keep]

lm, ls = labels.mean(axis=0), labels.std(axis=0) + 1e-8
ln = (labels - lm) / ls

N = len(images)
train_ds = torch.utils.data.TensorDataset(
    torch.tensor(images[:int(N * 0.9)]), torch.tensor(ln[:int(N * 0.9)]))
val_ds = torch.utils.data.TensorDataset(
    torch.tensor(images[int(N * 0.9):]), torch.tensor(ln[int(N * 0.9):]))
dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True)
dv = torch.utils.data.DataLoader(val_ds, batch_size=args.batch)
print(f"Total {N} pairs; train {len(train_ds)} / val {len(val_ds)}")


# --- Model (same as training, proj 512) ---
class Enc(nn.Module):
    def __init__(self, od=24, fd=128, proj_hidden=(512,)):
        super().__init__()
        layers = [
            nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
        ]
        dims = [8192] + list(proj_hidden) + [fd]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.enc = nn.Sequential(*layers)
        self.hd = nn.Linear(fd, od)

    def forward(self, x):
        f = self.enc(x)
        return self.hd(f), f


m = Enc().to(DEVICE)
ck = torch.load(args.ckpt, map_location="cpu")
m.enc.load_state_dict(ck['encoder_state'])
assert tuple(ck['label_mean'].shape) == (24,), ck['label_mean'].shape
print("Loaded encoder_state; label dim =", tuple(ck['label_mean'].shape))

# --- Refit regression head (freeze encoder) ---
for p in m.enc.parameters():
    p.requires_grad = False
opt = torch.optim.Adam(m.hd.parameters(), lr=args.lr)
crit = nn.MSELoss()
print(f"Refitting 128->24 head for {args.head_epochs} epochs (encoder frozen)...")
for ep in range(args.head_epochs):
    m.train()
    tl = 0
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        p, _ = m(x)
        loss = crit(p, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tl += loss.item()
    if (ep + 1) % 10 == 0:
        print(f"  head ep {ep + 1:3d}: train={tl / len(dl):.4f}")

# --- Evaluate on validation set ---
m.eval()
preds, targs, feats = [], [], []
with torch.no_grad():
    for x, y in dv:
        x, y = x.to(DEVICE), y.to(DEVICE)
        p, f = m(x)
        preds.append(p.cpu())
        targs.append(y.cpu())
        feats.append(f.cpu())
preds = torch.cat(preds).numpy()
targs = torch.cat(targs).numpy()
feats = torch.cat(feats).numpy()

ss_res = ((preds - targs) ** 2).sum(axis=0)
ss_tot = ((targs - targs.mean(axis=0)) ** 2).sum(axis=0) + 1e-8
r2 = 1.0 - ss_res / ss_tot
rmse = np.sqrt(((preds - targs) ** 2).mean(axis=0))

std = feats.std(axis=0)
dead = int((std < 1e-6).sum())

# --- Export ---
with open(args.out + '_perlabel.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['label', 'group', 'r2', 'rmse_z'])
    for i, name in enumerate(KEPT_NAMES):
        grp = 'sensor' if name.startswith('sensor') else ('gap' if name == 'gap' else 'LAC')
        w.writerow([name, grp, f'{r2[i]:.4f}', f'{rmse[i]:.4f}'])

with open(args.out + '_latentstd.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['dim', 'std'])
    for i in range(len(std)):
        w.writerow([i, f'{std[i]:.6f}'])

val_mse = float(((preds - targs) ** 2).mean())
print(f"\nval MSE (z-scored, refitted head) = {val_mse:.4f}")
print(f"R2 per-task: min={r2.min():.4f} max={r2.max():.4f} macro(mean)={r2.mean():.4f}")
print(f"latent std: mean={std.mean():.4f} min={std.min():.4f} max={std.max():.4f} "
      f"dead={dead}/{len(std)}")
print(f"Exported:\n  {args.out}_perlabel.csv\n  {args.out}_latentstd.csv")
