"""
TQC2 pre-training audit — headless (no AC needed).

Covers: env/device, config.yml, C-drive plugin config.py alignment, checkpoint,
visual-backbone injection, freeze logic, forward sanity, TQC wiring.
Exit 0 = all critical checks pass.
"""
import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

ROOT = r"E:\ours4(tqc2)"
C_DRIVE = r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\apps\python\sensors_par\config.py"
LOCAL = os.path.join(ROOT, r"assetto_corsa_gym\AssettoCorsaPlugin\plugins\sensors_par\config.py")
CKPT = os.path.join(ROOT, "phase1_encoder_24d_linear.pth")

sys.path.insert(0, os.path.join(ROOT, "algorithm", "discor"))

FAILED = []
def check(name, cond, detail=""):
    s = "PASS" if cond else "FAIL"
    print(f"[{s}] {name}" + (f"   ({detail})" if detail else ""))
    if not cond:
        FAILED.append(name)
    return bool(cond)

def cfg_field(path, field):
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(rf"self\.{field}\s*=\s*(.+)", txt)
    return m.group(1).split("#")[0].strip() if m else "MISSING"

print("=" * 74)
print("TQC2 pre-training audit")
print("=" * 74)

# ---- A. environment -------------------------------------------------------
print("\n--- A. environment ---")
print(f"[INFO] torch {torch.__version__}")
cuda_ok = torch.cuda.is_available()
check("CUDA available (train.py asserts cuda)", cuda_ok)
if cuda_ok:
    print(f"[INFO] GPU = {torch.cuda.get_device_name(0)}")
device = torch.device("cuda" if cuda_ok else "cpu")

# ---- B. config.yml --------------------------------------------------------
print("\n--- B. config.yml ---")
cfg = OmegaConf.load(os.path.join(ROOT, "config.yml"))
ac = cfg.AssettoCorsa
tqc = cfg.TQC
check("visual_encoder_type == phase1_pretrained", ac.visual_encoder_type == "phase1_pretrained", f"{ac.visual_encoder_type}")
check("screen_capture_enable == True", bool(ac.screen_capture_enable))
check("ego_sampling_freq == 25", ac.ego_sampling_freq == 25, f"{ac.ego_sampling_freq}")
check("color_mode == bgr", ac.color_mode == "bgr", f"{ac.color_mode}")
check("final_image 320x240", ac.final_image_width == 320 and ac.final_image_height == 240)
check("track", ac.track == "ks_barcelona-layout_gp", f"{ac.track}")
check("car", ac.car == "ks_ferrari_f2004", f"{ac.car}")
check("critic_global_course_points == True", bool(ac.critic_global_course_points))
check("TQC num_quantiles/critics/drop", tqc.num_quantiles == 25 and tqc.num_critics == 3 and tqc.top_quantiles_to_drop == 6,
      f"q={tqc.num_quantiles} c={tqc.num_critics} drop={tqc.top_quantiles_to_drop}")
check("TQC gamma/nstep", tqc.gamma == 0.99 and tqc.nstep == 3, f"gamma={tqc.gamma} nstep={tqc.nstep}")

# ---- C. plugin config.py alignment ---------------------------------------
print("\n--- C. plugin config.py (C-drive = running) vs config.yml ---")
print("[INFO] C-drive config.py fields:")
for f in ["sampling_freq", "ego_sampling_freq", "screen_capture_enable",
          "screen_capture_freq", "color_mode", "final_image_width",
          "final_image_height", "config_python_executable"]:
    print(f"        {f} = {cfg_field(C_DRIVE, f)}")

cd_ego = cfg_field(C_DRIVE, "ego_sampling_freq")
check("C-drive ego_sampling_freq == 25 (matches config.yml)", cd_ego == "25", f"got {cd_ego}")
cd_cm = cfg_field(C_DRIVE, "color_mode")
check("C-drive color_mode == bgr", cd_cm == '"bgr"', f"got {cd_cm}")
cd_sc = cfg_field(C_DRIVE, "screen_capture_enable")
check("C-drive screen_capture_enable == True", cd_sc == "True", f"got {cd_sc}")

print("[INFO] local E:\\ copy (repo template, NOT used at runtime):")
print(f"        ego_sampling_freq = {cfg_field(LOCAL, 'ego_sampling_freq')}")
print(f"        screen_capture_enable = {cfg_field(LOCAL, 'screen_capture_enable')}")
print(f"        screen_capture_freq = {cfg_field(LOCAL, 'screen_capture_freq')}")
print(f"        color_mode = {cfg_field(LOCAL, 'color_mode')}")
print(f"        config_python_executable = {cfg_field(LOCAL, 'config_python_executable')}")
print("[INFO] (local copy differs from C-drive on screen_capture_enable/freq/color_mode/"
      "python_executable — irrelevant at runtime, only a heads-up if you re-deploy from it)")

# ---- D. checkpoint --------------------------------------------------------
print("\n--- D. checkpoint ---")
ck = None
if check("checkpoint exists", os.path.exists(CKPT), CKPT):
    ck = torch.load(CKPT, map_location="cpu")
    check("keys: encoder_state/label_mean/label_std",
          all(k in ck for k in ("encoder_state", "label_mean", "label_std")), f"{sorted(ck.keys())}")
    check("label dim == 24 (24d not 22d)", tuple(ck["label_mean"].shape) == (24,),
          f"{tuple(ck['label_mean'].shape)}")
    enc_state = ck["encoder_state"]
    check("encoder_state has 10 tensors", len(enc_state) == 10, f"{len(enc_state)}")

# ---- E. architecture + injection -----------------------------------------
print("\n--- E. visual backbone injection ---")
from discor.network import VisualEncoder, GaussianPolicy

enc = VisualEncoder(in_channels=3, feature_dim=128)
check("last submodule is Linear (no trailing ReLU)", isinstance(enc.encoder[-1], nn.Linear),
      f"{type(enc.encoder[-1]).__name__}")

if ck is not None:
    st = {f"encoder.{k}": v for k, v in enc_state.items()}
    miss, unexp = enc.load_state_dict(st, strict=False)
    check("checkpoint strict-loads into VisualEncoder", not miss and not unexp,
          f"missing={list(miss)} unexpected={list(unexp)}")
    check("FC out == 128", tuple(enc_state["9.weight"].shape) == (128, 8192),
          f"{tuple(enc_state['9.weight'].shape)}")

policy = GaussianPolicy(proprio_dim=25, action_dim=3, hidden_units=[256, 256, 256],
                        use_image=True, image_feature_dim=128,
                        visual_encoder_type="phase1_pretrained").to(device)
ve = policy.visual_encoder

if ck is not None:
    md = max((ve.state_dict()[f"encoder.{k}"] - v.to(device)).abs().max().item()
             for k, v in enc_state.items())
    check("policy.visual_encoder == checkpoint (injection OK)", md < 1e-6, f"max|diff|={md:.2e}")

trainable = [n for n, p in ve.named_parameters() if p.requires_grad]
frozen = [n for n, p in ve.named_parameters() if not p.requires_grad]
check("conv frozen", all("encoder.9" not in n for n in frozen), f"{len(frozen)} frozen")
check("only FC trainable", len(trainable) == 2 and all("encoder.9" in n for n in trainable),
      f"{trainable}")
nt = sum(p.numel() for p in ve.parameters() if p.requires_grad)
check("trainable FC == 1,048,704", nt == 1048704, f"{nt:,}")

# ---- F. forward sanity ----------------------------------------------------
print("\n--- F. forward sanity ---")
policy.eval()
with torch.no_grad():
    img = torch.randn(1, 3, 64, 64, device=device)
    prop = torch.randn(1, 25, device=device)
    lat = ve(img)
    action, entropy, mean = policy(prop, img)
check("latent (1,128)", tuple(lat.shape) == (1, 128), f"{tuple(lat.shape)}")
check("action (1,3) in [-1,1]", tuple(action.shape) == (1, 3) and bool(((action >= -1) & (action <= 1)).all()))
check("latent finite", bool(torch.isfinite(lat).all()))
with torch.no_grad():
    dead = int((ve(torch.randn(64, 3, 64, 64, device=device)).std(dim=0) < 1e-6).sum())
check("no dead latent dims", dead == 0, f"{dead}/128")

# ---- G. TQC wiring --------------------------------------------------------
print("\n--- G. TQC algorithm wiring ---")
from discor.algorithm import TQC
tqc_kwargs = dict(OmegaConf.to_container(tqc))
algo = TQC(actor_dim=25, critic_dim=552, action_dim=3, device=device, seed=0,
           use_image=True, visual_encoder_type="phase1_pretrained", **tqc_kwargs)
check("TQC instantiated", algo is not None)
check("critic ensemble == 3 critics", len(algo._online_q_net.critics) == 3)
n_opt = sum(p.numel() for g in algo._policy_optim.param_groups for p in g["params"])
n_tr = sum(p.numel() for p in algo._policy_net.parameters() if p.requires_grad)
check("optimizer excludes frozen conv", n_opt == n_tr, f"opt={n_opt:,} trainable={n_tr:,}")
obs = {"proprio": np.random.randn(25).astype(np.float32),
       "image": np.random.randn(3, 64, 64).astype(np.float32)}
act, ent = algo.explore(obs)
check("explore() -> action (3,)", act.shape == (3,) and np.isfinite(act).all(), f"{act.shape}")

# ---- summary --------------------------------------------------------------
print("\n" + "=" * 74)
if FAILED:
    print(f"RESULT: {len(FAILED)} FAILED -> {FAILED}")
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
print("Runtime-only (need AC running): ego_sampling_freq assert, track/car name, live actor/critic dims.")
sys.exit(0)
