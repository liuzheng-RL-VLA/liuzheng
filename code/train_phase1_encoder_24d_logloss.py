"""
Phase 1: Train visual encoder on 24 track-geometry labels (26 -> 24).
COPY of train_phase1_encoder_24d.py with one addition: per-epoch train/val loss
history is recorded and written to a CSV, and the best-val epoch is reported.
Training logic, hyperparameters, data loading and model are unchanged, so the
result reproduces the original val loss (proj512 -> 0.1217).

Run (does NOT overwrite the existing checkpoint):
  D:\\Anaconda\\envs\\p309\\python.exe train_phase1_encoder_24d_logloss.py ^
      --proj 512 --lr 3e-4 --batch 256 --wd 1e-5 --epochs 100 ^
      --out E:\\ours4(tqc2)\\proj512_100ep_rerun.pth
"""
import os, argparse, csv, numpy as np, torch, torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=r'E:\ours4(tqc2)\phase1_data')
parser.add_argument('--out', default=r'E:\ours4(tqc2)\proj512_100ep_rerun.pth')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--wd', type=float, default=1e-5)
parser.add_argument('--proj', default='',
                    help="comma-separated intermediate FC dims of the projection "
                         "head. ''=8192->128, '512'=8192->512->128, '1024,256'=...")
args = parser.parse_args()


def parse_proj(s):
    """Parse '--proj' into a tuple of intermediate projection dims."""
    s = (s or '').strip()
    if not s or s.lower() == 'none':
        return ()
    return tuple(int(x) for x in s.split(',') if x.strip())


PROJ_HIDDEN = parse_proj(args.proj)

DROP_DIMS = [12, 25]   # out_of_track, rl_point
KEPT_NAMES = ([f'sensor_{i}' for i in range(11)] + ['gap'] +
              [f'LAC_{i}' for i in range(12)])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# --- Load data ---
print("Loading data from:", args.data)
all_imgs, all_labs = [], []
for f in sorted(os.listdir(args.data)):
    if f.endswith('.npz') and f.startswith('phase1_v2_'):
        d = np.load(os.path.join(args.data, f))
        all_imgs.append(d['images'])
        all_labs.append(d['labels'])

images = np.concatenate(all_imgs, axis=0)
labels = np.concatenate(all_labs, axis=0)

od_full = labels.shape[1]
keep = [i for i in range(od_full) if i not in DROP_DIMS]
labels = labels[:, keep]
od = labels.shape[1]
print(f"Total: {images.shape[0]} pairs, labels {od_full} -> {od} dims "
      f"(dropped indices {DROP_DIMS})")

# Normalize (z-score, same as 26-dim training)
lm, ls = labels.mean(axis=0), labels.std(axis=0) + 1e-8
ln = (labels - lm) / ls

# Split
N = len(images)
ds = torch.utils.data.TensorDataset(
    torch.tensor(images[:int(N*0.9)]), torch.tensor(ln[:int(N*0.9)]))
vl = torch.utils.data.TensorDataset(
    torch.tensor(images[int(N*0.9):]), torch.tensor(ln[int(N*0.9):]))
dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
dv = torch.utils.data.DataLoader(vl, batch_size=args.batch)

# --- Model (same conv encoder, 24-dim head) ---
class Enc(nn.Module):
    """Conv encoder (fixed 4-layer CNN) + configurable projection head."""
    def __init__(self, od=24, fd=128, proj_hidden=()):
        super().__init__()
        layers = [
            nn.Conv2d(3,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),
            nn.Conv2d(128,256,4,2,1),nn.ReLU(),nn.Conv2d(256,512,4,2,1),nn.ReLU(),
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

m = Enc(od=od, fd=128, proj_hidden=PROJ_HIDDEN).to(DEVICE)
opt = torch.optim.Adam(m.parameters(), lr=args.lr, weight_decay=args.wd)
crit = nn.MSELoss()
print(f"Params: {sum(p.numel() for p in m.parameters()):,}")
print("Projection head: 8192" + "".join(f" -> {d}" for d in PROJ_HIDDEN) + " -> 128")

# --- Train ---
best = float('inf')
best_epoch = -1
history = []  # list of (epoch, train_loss, val_loss)
for ep in range(args.epochs):
    m.train(); tl = 0
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        p, _ = m(x); loss = crit(p, y)
        opt.zero_grad(); loss.backward(); opt.step()
        tl += loss.item()
    m.eval(); vl_ = 0
    with torch.no_grad():
        for x, y in dv:
            x, y = x.to(DEVICE), y.to(DEVICE)
            p, _ = m(x); vl_ += crit(p, y).item()
    vl_ /= len(dv)
    tla = tl / len(dl)
    history.append((ep + 1, tla, vl_))
    if vl_ < best:
        best = vl_
        best_epoch = ep + 1
        torch.save({'encoder_state': m.enc.state_dict(), 'label_mean': lm, 'label_std': ls}, args.out)
    if (ep + 1) % 5 == 0:
        print(f"  Ep {ep+1:3d}: train={tla:.4f}  val={vl_:.4f}")

print(f"Done. Best val: {best:.4f} at epoch {best_epoch} -> {args.out}")

# --- Write per-epoch loss history to CSV ---
csv_path = os.path.splitext(args.out)[0] + '_loss.csv'
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['epoch', 'train_loss', 'val_loss'])
    w.writerows(history)
print(f"Loss history saved to {csv_path}")

# --- Report latent stats ---
m.eval()
feats = []
with torch.no_grad():
    for x, _ in dv:
        _, f = m(x.to(DEVICE))
        feats.append(f.cpu())
feats = torch.cat(feats, dim=0).numpy()
std = feats.std(axis=0)
dead = int((std < 1e-6).sum())
near_zero = float((np.abs(feats).mean(axis=0) < 1e-3).mean())
print(f"feature {feats.shape[1]}-dim: dead/constant units = {dead}/{feats.shape[1]}, "
      f"near-zero ratio = {near_zero:.4f}, mean per-dim std = {std.mean():.4f}")

# --- Report per-task R² (macro) ---
m.eval()
preds, targs = [], []
with torch.no_grad():
    for x, y in dv:
        p, _ = m(x.to(DEVICE))
        preds.append(p.cpu())
        targs.append(y.cpu())
preds = torch.cat(preds, dim=0).numpy()
targs = torch.cat(targs, dim=0).numpy()
ss_res = ((preds - targs) ** 2).sum(axis=0)
ss_tot = ((targs - targs.mean(axis=0)) ** 2).sum(axis=0) + 1e-8
r2 = 1.0 - ss_res / ss_tot
print(f"R² per-task: min={r2.min():.4f}  max={r2.max():.4f}  macro(mean)={r2.mean():.4f}")
