"""
Quick test: verify visual asymmetric SAC pipeline loads correctly.
Runs in <5 seconds, no simulator needed.
"""
import sys, torch
sys.path.insert(0, r"E:\ours\algorithm\discor")
sys.path.insert(0, r"E:\ours\assetto_corsa_gym")

from discor.algorithm.sac import SAC
from discor.network import GaussianPolicy, VisualEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
print()

# 1. Check encoder .pth
print("[1] Checking phase1_encoder.pth...")
ckpt = torch.load("E:/ours/phase1_encoder.pth", map_location="cpu")
assert len(ckpt["encoder_state"]) == 10, f"Bad layers: {len(ckpt['encoder_state'])}"
assert ckpt["label_mean"].shape == (26,), f"Bad label shape: {ckpt['label_mean'].shape}"
print(f"    OK: 10 layers, labels=(26,)")

# 2. Load VisualEncoder
print("[2] Loading VisualEncoder with phase1 weights...")
encoder = VisualEncoder(in_channels=3, feature_dim=128)
state = {f"encoder.{k}": v for k, v in ckpt["encoder_state"].items()}
encoder.load_state_dict(state, strict=True)
encoder.to(DEVICE)
encoder.eval()

img = torch.randn(4, 3, 64, 64).to(DEVICE)
with torch.no_grad():
    feat = encoder(img)
assert feat.shape == (4, 128)
assert feat.std() > 0.01, f"Dead encoder! std={feat.std():.6f}"
print(f"    OK: (4,3,64,64) -> (4,128)  std={feat.std():.3f}")

# 3. Create GaussianPolicy (same as training)
print("[3] Creating GaussianPolicy (phase1_pretrained mode)...")
policy = GaussianPolicy(
    proprio_dim=25, action_dim=3,
    hidden_units=[256, 256, 256],
    use_image=True, image_feature_dim=128,
    visual_encoder_type="phase1_pretrained"
).to(DEVICE)
policy.eval()
print(f"    OK: params={sum(p.numel() for p in policy.parameters()):,}")

# 4. Check freeze strategy
print("[4] Checking freeze strategy...")
frozen, trainable = 0, 0
for name, p in policy.named_parameters():
    if "visual_encoder" in name:
        if p.requires_grad:
            trainable += p.numel()
            print(f"    TRAIN: {name}  ({p.numel():,})")
        else:
            frozen += p.numel()
print(f"    Frozen: {frozen:,}  Trainable: {trainable:,}")
assert frozen > 2_000_000, f"Too few frozen params: {frozen}"
assert trainable > 100_000, f"Too few trainable params: {trainable}"

# 5. Forward pass: image + proprio -> action
print("[5] Forward pass (image + proprio -> action)...")
prop = torch.randn(4, 25).to(DEVICE)
with torch.no_grad():
    actions, entropies, means = policy(prop, img)
assert actions.shape == (4, 3)
assert entropies.shape == (4, 1)
print(f"    actions: range=[{actions.min():.3f}, {actions.max():.3f}]")
print(f"    entropy: mean={entropies.mean():.4f}")

# 6. Different inputs -> different actions
print("[6] Different inputs produce different actions...")
img2 = torch.randn(4, 3, 64, 64).to(DEVICE)
prop2 = torch.randn(4, 25).to(DEVICE)
with torch.no_grad():
    a1, _, _ = policy(prop, img)
    a2, _, _ = policy(prop2, img2)
diff = (a1 - a2).abs().mean().item()
print(f"    action diff: {diff:.4f}")
assert diff > 0.01, f"Policy collapsed! All inputs -> same action (diff={diff})"

# 7. Create full SAC (same as train.py)
print("[7] Creating SAC algorithm (same as train.py)...")
algo = SAC(
    actor_dim=25, critic_dim=660, action_dim=3,
    device=DEVICE, seed=0,
    use_image=True, visual_encoder_type="phase1_pretrained",
    gamma=0.992, nstep=3,
    policy_lr=0.0003, q_lr=0.0003, entropy_lr=0.0003,
    policy_hidden_units=[256, 256, 256],
    q_hidden_units=[256, 256, 256],
)
print(f"    OK: SAC created")

# 8. Explore with dict observation (same as training loop)
print("[8] Testing explore() with dict obs (same as training)...")
actor_obs = {
    "image": torch.rand(3, 64, 64),
    "proprio": torch.rand(25),
}
action, entropies = algo.explore(actor_obs)
assert action.shape == (3,)
print(f"    action: {action}")

print(f"\n=== ALL 8 CHECKS PASSED ===")
print(f"Visual pipeline is working — same as 135400.")
