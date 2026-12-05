"""
Phase 1: Train visual encoder on 24 track-geometry labels WITHOUT the final ReLU.

Minimal change vs train_phase1_encoder_24d.py: the ReLU that followed
Linear(8192, 128) is removed, so the 128-dim embedding becomes a signed linear
latent representation. Everything else is identical:
  - same 4 conv layers (each followed by its own ReLU, kept)
  - same regression head Linear(128, 24)
  - same 24 labels (out_of_track / rl_point already dropped)
  - same data, z-score normalization, 90/10 split, Adam lr=1e-3, 100 epochs, batch 128

Output (does NOT overwrite the ReLU-variant checkpoint):
  E:\\ours4(tqc2)\\phase1_encoder_24d_linear.pth   {encoder_state, label_mean, label_std}

Metrics reported after training:
  - validation MSE (normalized targets, joint training; compare to 0.1329 for the
    ReLU variant)
  - per-group (Sensors/Gap/LAC) MAE & RMSE in original units + R^2, via a refit
    linear probe Linear(128->24) on the FROZEN feature (same probe protocol as
    audit_backbone_forward.py / compare_encoder_26vs24.py)
  - 128-dim latent stats on the val split: per-dim mean/std, dead count
    (std<1e-6), near-zero count (max|f|<1e-3), small-std count (std<1e-3)
"""
import os, argparse, numpy as np, torch, torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=r'E:\ours4(tqc2)\phase1_data')
parser.add_argument('--out', default=r'E:\ours4(tqc2)\phase1_encoder_24d_linear.pth')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--batch', type=int, default=128)
args = parser.parse_args()

DROP_DIMS = [12, 25]   # out_of_track, rl_point
KEPT_NAMES = ([f'sensor_{i}' for i in range(11)] + ['gap'] +
              [f'LAC_{i}' for i in range(12)])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# --- Load data (identical to the 24d script) ---
print("Loading data from:", args.data)
all_imgs, all_labs = [], []
for f in sorted(os.listdir(args.data)):
    if f.endswith('.npz') and f.startswith('phase1_v2_'):
        d = np.load(os.path.join(args.data, f))
        all_imgs.append(d['images']); all_labs.append(d['labels'])
images = np.concatenate(all_imgs, axis=0)
labels = np.concatenate(all_labs, axis=0)
od_full = labels.shape[1]
keep = [i for i in range(od_full) if i not in DROP_DIMS]
labels = labels[:, keep]
od = labels.shape[1]
print(f"Total: {images.shape[0]} pairs, labels {od_full} -> {od} dims (dropped {DROP_DIMS})")

lm, ls = labels.mean(axis=0), labels.std(axis=0) + 1e-8
ln = (labels - lm) / ls

N = len(images); split = int(N * 0.9)
ds = torch.utils.data.TensorDataset(torch.tensor(images[:split]), torch.tensor(ln[:split]))
vl = torch.utils.data.TensorDataset(torch.tensor(images[split:]), torch.tensor(ln[split:]))
dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
dv = torch.utils.data.DataLoader(vl, batch_size=args.batch)

# --- Model: 4 conv (+ReLU each), then Linear(8192,128) with NO trailing ReLU ---
class Enc(nn.Module):
    def __init__(self, od=24, fd=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),
            nn.Conv2d(128,256,4,2,1),nn.ReLU(),nn.Conv2d(256,512,4,2,1),nn.ReLU(),
            nn.Flatten(),nn.Linear(8192,fd))   # <-- final ReLU removed here
        self.hd = nn.Linear(fd, od)
    def forward(self, x):
        f = self.enc(x)
        return self.hd(f), f

m = Enc(od=od, fd=128).to(DEVICE)
opt = torch.optim.Adam(m.parameters(), lr=args.lr)
crit = nn.MSELoss()
print(f"Params: {sum(p.numel() for p in m.parameters()):,}")

# --- Train (identical hyperparams) ---
best = float('inf')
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
    if vl_ < best:
        best = vl_
        torch.save({'encoder_state': m.enc.state_dict(), 'label_mean': lm, 'label_std': ls}, args.out)
    if (ep+1) % 20 == 0:
        print(f"  Ep {ep+1:3d}: train={tl/len(dl):.4f}  val={vl_:.4f}")

print(f"Done. Best val (normalized MSE): {best:.4f} -> {args.out}")

# --- Evaluate on best checkpoint ---
ck = torch.load(args.out, map_location="cpu")
m2 = Enc(od=od, fd=128).to(DEVICE)
m2.enc.load_state_dict(ck['encoder_state'])
m2.eval()
lm = ck['label_mean']; ls = ck['label_std']

X = torch.tensor(images)
feats = []
with torch.no_grad():
    for i in range(0, len(X), 512):
        feats.append(m2.enc(X[i:i+512].to(DEVICE)).cpu())
feats = torch.cat(feats, dim=0).numpy()

# latent stats on val split
fv = feats[split:]
pd_mean = fv.mean(axis=0); pd_std = fv.std(axis=0)
dead = int((pd_std < 1e-6).sum())
near_zero = int((np.abs(fv).max(axis=0) < 1e-3).sum())
small_std = int((pd_std < 1e-3).sum())
print("\n128-dim latent stats (val split):")
print(f"  per-dim mean:  min={pd_mean.min():+.4f}  median={np.median(pd_mean):+.4f}  max={pd_mean.max():+.4f}")
print(f"  per-dim std:   min={pd_std.min():.5f}  median={np.median(pd_std):.5f}  max={pd_std.max():.5f}")
print(f"  dead (std<1e-6):        {dead}/128")
print(f"  near-zero (max|f|<1e-3): {near_zero}/128")
print(f"  small-std (std<1e-3):    {small_std}/128")

# refit linear probe on frozen features (same protocol as audit/compare)
Ftr = torch.tensor(feats[:split], dtype=torch.float32)
Fvl = torch.tensor(feats[split:], dtype=torch.float32)
ytr = torch.tensor(ln[:split], dtype=torch.float32)
yvl = torch.tensor(ln[split:], dtype=torch.float32)

probe = nn.Linear(128, od).to(DEVICE)
opt2 = torch.optim.Adam(probe.parameters(), lr=1e-2)
crit2 = nn.MSELoss()
for ep in range(100):
    probe.train()
    perm = torch.randperm(len(Ftr))
    for i in range(0, len(Ftr), 512):
        idx = perm[i:i+512]
        xb = Ftr[idx].to(DEVICE); yb = ytr[idx].to(DEVICE)
        p = probe(xb); loss = crit2(p, yb)
        opt2.zero_grad(); loss.backward(); opt2.step()
probe.eval()
preds_norm = []
with torch.no_grad():
    for i in range(0, len(Fvl), 512):
        preds_norm.append(probe(Fvl[i:i+512].to(DEVICE)).cpu())
preds_norm = torch.cat(preds_norm, dim=0).numpy()

preds_orig = preds_norm * ls + lm
targets_orig = labels[split:]

r2s, maes, rmses = [], [], []
for i in range(od):
    y = yvl[:, i].numpy(); p = preds_norm[:, i]
    ss_res = ((y - p) ** 2).sum(); ss_tot = ((y - y.mean()) ** 2).sum() + 1e-8
    r2s.append(1 - ss_res / ss_tot)
    maes.append(np.abs(preds_orig[:, i] - targets_orig[:, i]).mean())
    rmses.append(np.sqrt(np.mean((preds_orig[:, i] - targets_orig[:, i]) ** 2)))
r2s = np.array(r2s); maes = np.array(maes); rmses = np.array(rmses)

groups = {'Sensors': range(0, 11), 'Gap': [11], 'LAC': range(12, 24)}
print("\nPer-group metrics (linear probe on frozen features, original units):")
print(f"  {'group':8s} {'MAE':>10s} {'RMSE':>10s} {'R^2':>7s}")
for gname, gidx in groups.items():
    gidx = list(gidx)
    print(f"  {gname:8s} {maes[gidx].mean():10.4f} {rmses[gidx].mean():10.4f} {r2s[gidx].mean():7.3f}")
print(f"  {'ALL 24':8s} {maes.mean():10.4f} {rmses.mean():10.4f} {r2s.mean():7.3f}  (median R^2={np.median(r2s):.3f})")

print("\nPer-dim (probe, original units):")
print(f"  {'name':12s} {'MAE':>10s} {'RMSE':>10s} {'R^2':>7s}")
for i, name in enumerate(KEPT_NAMES):
    print(f"  {name:12s} {maes[i]:10.4f} {rmses[i]:10.4f} {r2s[i]:7.3f}")
