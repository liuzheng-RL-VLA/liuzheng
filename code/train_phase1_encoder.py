"""
Phase 1: Train visual encoder to predict track geometry from images.
Usage: python train_phase1_encoder.py [--data E:/ours/phase1_data] [--out E:/ours/phase1_encoder.pth]
"""
import os, sys, argparse, numpy as np, torch, torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--data', default=r'E:\ours\phase1_data')
parser.add_argument('--out', default=r'E:\ours\phase1_encoder.pth')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--batch', type=int, default=128)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# --- Load data ---
print("Loading data from:", args.data)
all_imgs, all_labs = [], []
for f in sorted(os.listdir(args.data)):
    if f.endswith('.npz') and f.startswith('phase1_'):
        d = np.load(os.path.join(args.data, f))
        all_imgs.append(d['images'])
        all_labs.append(d['labels'])
        print(f"  {f}: {d['images'].shape[0]} pairs")

images = np.concatenate(all_imgs, axis=0)
labels = np.concatenate(all_labs, axis=0)
print(f"Total: {images.shape[0]} pairs")

# Normalize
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

# --- Model ---
class Enc(nn.Module):
    def __init__(self, od=25, fd=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),
            nn.Conv2d(128,256,4,2,1),nn.ReLU(),nn.Conv2d(256,512,4,2,1),nn.ReLU(),
            nn.Flatten(),nn.Linear(8192,fd),nn.ReLU())
        self.hd = nn.Linear(fd, od)
    def forward(self, x):
        f = self.enc(x)
        return self.hd(f), f

m = Enc(od=26, fd=128).to(DEVICE)
opt = torch.optim.Adam(m.parameters(), lr=args.lr)
crit = nn.MSELoss()
print(f"Params: {sum(p.numel() for p in m.parameters()):,}")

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
    if (ep+1) % 20 == 0:
        print(f"  Ep {ep+1:3d}: train={tl/len(dl):.4f}  val={vl_:.4f}")

print(f"Done. Best val: {best:.4f} -> {args.out}")
