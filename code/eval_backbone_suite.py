# -*- coding: utf-8 -*-
"""Evaluate the three projection heads under one protocol.

Stage A: cache the frozen 128-d features of every image for each checkpoint.
Stage B: refit a 128->24 regression head on the training split (encoder frozen),
         evaluate on the held-out split, and report per-target metrics:
         R2, RMSE (z), RMSE (physical), MAE (physical), saturation share.
         Error bars come from grouping the held-out files into 5 subsets.

Run with the p309 interpreter (torch only, no package changes):
  D:\\Anaconda\\envs\\p309\\python.exe eval_backbone_suite.py

Writes only new files under OUT_DIR.
"""
import os
import csv
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

DATA_DIR = r"E:\ours4(tqc2) - 最终\phase1_data"
OUT_DIR = r"E:\论文\backbone_eval"
DROP_DIMS = [12, 25]
NAMES = ([f"sensor_{i}" for i in range(11)] + ["gap"] +
         [f"LAC_{i}" for i in range(12)])
GROUPS = (["sensor"] * 11) + ["gap"] + ["LAC"] * 12

CKPTS = {
    "proj128": (r"E:\ours4(tqc2) - 最终\proj_ablation\proj128_100ep_rerun.pth", ()),
    "proj512": (r"E:\ours4(tqc2) - 最终\phase1_encoder_24d_proj512.pth", (512,)),
    "proj1024_256": (r"E:\ours4(tqc2) - 最终\proj_ablation\proj1024_256_100ep_rerun3.pth",
                     (1024, 256)),
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0


class Enc(nn.Module):
    def __init__(self, fd=128, proj_hidden=()):
        super().__init__()
        layers = [nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(),
                  nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
                  nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
                  nn.Conv2d(256, 512, 4, 2, 1), nn.ReLU(), nn.Flatten()]
        dims = [8192] + list(proj_hidden) + [fd]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)


def list_files():
    return sorted(f for f in os.listdir(DATA_DIR)
                  if f.endswith(".npz") and f.startswith("phase1_v2_"))


def stage_a(name, ckpt_path, proj_hidden):
    """Cache features, raw labels and file index for one checkpoint."""
    out = os.path.join(OUT_DIR, f"feat_{name}.npz")
    if os.path.exists(out):
        print(f"[{name}] cache exists, skip: {out}")
        return out
    m = Enc(proj_hidden=proj_hidden).to(DEVICE).eval()
    ck = torch.load(ckpt_path, map_location="cpu")
    m.encoder.load_state_dict(ck["encoder_state"], strict=True)
    print(f"[{name}] loaded {os.path.basename(ckpt_path)}")

    feats, labs, fidx = [], [], []
    files = list_files()
    with torch.no_grad():
        for fi, f in enumerate(files):
            d = np.load(os.path.join(DATA_DIR, f))
            imgs = d["images"]
            lab = d["labels"][:, [i for i in range(d["labels"].shape[1])
                                  if i not in DROP_DIMS]]
            for s in range(0, len(imgs), 256):
                x = torch.from_numpy(imgs[s:s + 256]).to(DEVICE)
                feats.append(m(x).cpu().numpy())
            labs.append(lab)
            fidx.append(np.full(len(imgs), fi, np.int32))
            if (fi + 1) % 20 == 0:
                print(f"  [{name}] {fi + 1}/{len(files)} files")
    np.savez_compressed(out,
                        feats=np.concatenate(feats).astype(np.float32),
                        labels=np.concatenate(labs).astype(np.float32),
                        file_idx=np.concatenate(fidx),
                        label_mean=ck["label_mean"], label_std=ck["label_std"])
    print(f"[{name}] cached -> {out}")
    return out


def fit_head(x_tr, y_tr, seed=SEED, epochs=50, lr=3e-4, batch=256):
    torch.manual_seed(seed)
    head = nn.Linear(x_tr.shape[1], y_tr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    crit = nn.MSELoss()
    x_tr = torch.from_numpy(x_tr)
    y_tr = torch.from_numpy(y_tr)
    n = len(x_tr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb = x_tr[idx].to(DEVICE)
            yb = y_tr[idx].to(DEVICE)
            loss = crit(head(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head


def metrics(pred, true_z, true_raw, mean, std):
    res = {}
    mse = ((pred - true_z) ** 2).mean(axis=0)
    mae_z = np.abs(pred - true_z).mean(axis=0)
    ss_tot = ((true_z - true_z.mean(axis=0)) ** 2).sum(axis=0) + 1e-8
    ss_res = ((pred - true_z) ** 2).sum(axis=0)
    res["r2"] = 1.0 - ss_res / ss_tot
    res["rmse_z"] = np.sqrt(mse)
    res["rmse_phys"] = np.sqrt(mse) * std
    res["mae_phys"] = mae_z * std
    sat = []
    for i in range(true_raw.shape[1]):
        col = true_raw[:, i]
        sat.append(float((col == col.max()).mean() * 100) if NAMES[i].startswith("sensor")
                   else float("nan"))
    res["sat_pct"] = np.array(sat)
    return res


def stage_b(name, cache_path):
    d = np.load(cache_path)
    feats, labels = d["feats"], d["labels"]
    fidx = d["file_idx"]
    lm, ls = d["label_mean"].astype(np.float32), d["label_std"].astype(np.float32)
    ln = (labels - lm) / ls
    N = len(feats)
    split = int(N * 0.9)
    x_tr, y_tr = feats[:split], ln[:split]

    head = fit_head(x_tr, y_tr)
    with torch.no_grad():
        pred = head(torch.from_numpy(feats[split:]).to(DEVICE)).cpu().numpy()
    true_z, true_raw = ln[split:], labels[split:]
    m = metrics(pred, true_z, true_raw, lm, ls)

    # error bars: group the held-out samples by source file, 5 subsets
    val_files = np.unique(fidx[split:])
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(val_files))
    folds = np.array_split(order, 5)
    fold_metrics = []
    for fo in folds:
        sel = np.isin(fidx[split:], val_files[fo])
        mf = metrics(pred[sel], true_z[sel], true_raw[sel], lm, ls)
        fold_metrics.append(mf)
    for k in ("r2", "rmse_phys", "mae_phys"):
        arr = np.stack([f[k] for f in fold_metrics])
        m[k + "_fold_std"] = arr.std(axis=0)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"perlabel_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "group", "r2", "r2_fold_std", "rmse_z",
                    "rmse_phys", "mae_phys", "sat_pct"])
        for i, nm in enumerate(NAMES):
            w.writerow([nm, GROUPS[i], f"{m['r2'][i]:.4f}",
                        f"{m['r2_fold_std'][i]:.4f}", f"{m['rmse_z'][i]:.4f}",
                        f"{m['rmse_phys'][i]:.4f}", f"{m['mae_phys'][i]:.4f}",
                        "" if np.isnan(m["sat_pct"][i]) else f"{m['sat_pct'][i]:.1f}"])
    np.savez(os.path.join(OUT_DIR, f"pred_{name}.npz"), pred=pred,
             true_z=true_z, true_raw=true_raw, file_idx=fidx[split:])

    summary = {
        "checkpoint": name,
        "n_train": int(split), "n_val": int(N - split),
        "n_val_files": int(len(val_files)),
        "macro_r2": float(m["r2"].mean()),
        "macro_r2_fold_std": float(m["r2_fold_std"].mean()),
        "macro_rmse_phys": float(np.nanmean(m["rmse_phys"])),
        "macro_mae_phys": float(np.nanmean(m["mae_phys"])),
    }
    print(f"[{name}] macro R2={summary['macro_r2']:.4f} "
          f"(fold std {summary['macro_r2_fold_std']:.4f})  "
          f"macro RMSE_phys={summary['macro_rmse_phys']:.3f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["a", "b", "all"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.stage in ("a", "all"):
        for name, (path, proj) in CKPTS.items():
            stage_a(name, path, proj)

    if args.stage in ("b", "all"):
        summaries = []
        for name in CKPTS:
            summaries.append(stage_b(name, os.path.join(OUT_DIR, f"feat_{name}.npz")))
        with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
            json.dump(summaries, f, indent=2)
        print("\n=== summary ===")
        for s in summaries:
            print(f"{s['checkpoint']:<14} macroR2={s['macro_r2']:.4f} "
                  f"±{s['macro_r2_fold_std']:.4f}  "
                  f"RMSE_phys={s['macro_rmse_phys']:.3f}  "
                  f"MAE_phys={s['macro_mae_phys']:.3f}")


if __name__ == "__main__":
    main()
