"""
Phase 1: Train visual encoder on 24 track-geometry labels (26 -> 24).

Drops two labels that are mis-formulated as regression targets:
  - out_of_track (idx 12): binary contact flag (98.9% zeros). Regression only
    learns "predict the mean" (MAE ~= mean-abs-deviation baseline). Reference
    (Imamura 2021) keeps the contact flag as a Phase-2 dedicated feature read
    directly from the simulator, NOT as a Phase-1 image-regression target.
  - rl_point     (idx 25): discrete racing-line index (0-2986). A classification
    target; regression only recovers the coarse "which section" trend (MAE ~80
    points), not the exact point.

Kept 24 dims: sensor_0..10 (11) + gap (1) + LAC_0..11 (12).
Label column order (from check_encoder_data.py): [sensor_0..10, gap,
out_of_track, LAC_0..11, rl_point].

Output (does NOT overwrite the 26-dim checkpoint):
  E:\\ours4(tqc2)\\phase1_encoder_24d.pth   {encoder_state, label_mean, label_std}

The projection head (Flatten -> ... -> 128) is configurable via --proj; the
final 128-dim embedding has NO ReLU (keeps positive/negative responses). The
RL side (network.py VisualEncoder) must be built with the SAME proj_hidden.
"""
import os, argparse, numpy as np, torch, torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=r'E:\ours4(tqc2)\phase1_data')
parser.add_argument('--out', default=r'E:\ours4(tqc2)\phase1_encoder_24d.pth')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--wd', type=float, default=1e-5)
parser.add_argument('--proj', default='',
                    help="comma-separated intermediate FC dims of the projection "
                         "head. ''=8192->128 (baseline), '512'=8192->512->128, "
                         "'1024,256'=8192->1024->256->128. Final 128 has no ReLU.")
args = parser.parse_args()


def parse_proj(s):
    """Parse '--proj' into a tuple of intermediate projection dims."""
    s = (s or '').strip()
    if not s or s.lower() == 'none':
        return ()
    return tuple(int(x) for x in s.split(',') if x.strip())


PROJ_HIDDEN = parse_proj(args.proj)

# 26-dim label order -> drop the two non-regression dims.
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
    """Conv encoder (fixed 4-layer CNN) + configurable projection head.

    Projection: 8192 -> *proj_hidden -> fd. Intermediate hidden layers get
    ReLU (nonlinear feature recombination); the final fd-dim embedding has NO
    ReLU so it keeps positive and negative responses (no dead latent dims).
    """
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
    if (ep+1) % 5 == 0:
        print(f"  Ep {ep+1:3d}: train={tl/len(dl):.4f}  val={vl_:.4f}")

print(f"Done. Best val: {best:.4f} -> {args.out}")

# --- Report latent stats: variance, dead (constant) units, near-zero ratio ---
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

# --- Report per-task R² (macro) on the validation set ---
# R² is scale-invariant, so computing on z-scored labels = R² on raw labels.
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
