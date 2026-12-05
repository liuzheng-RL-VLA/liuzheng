import torch
from torch import nn
from torch.distributions import Normal


def initialize_weights_xavier(m, gain=1.0):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_uniform_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def create_linear_network(input_dim, output_dim, hidden_units=[],
                          hidden_activation=nn.ReLU(), output_activation=None,
                          initializer=initialize_weights_xavier):
    assert isinstance(input_dim, int) and isinstance(output_dim, int)
    assert isinstance(hidden_units, list) or isinstance(hidden_units, list)

    layers = []
    units = input_dim
    for next_units in hidden_units:
        layers.append(nn.Linear(units, next_units))
        layers.append(hidden_activation)
        units = next_units

    layers.append(nn.Linear(units, output_dim))
    if output_activation is not None:
        layers.append(output_activation)

    return nn.Sequential(*layers).apply(initialize_weights_xavier)


class BaseNetwork(nn.Module):

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))


class VisualEncoder(BaseNetwork):
    """4-layer stride-2 CNN: (B, 3, 64, 64) -> (B, feature_dim).

    The conv backbone is fixed; only the projection head (Flatten -> ... ->
    feature_dim) varies. proj_hidden lists intermediate FC dims, each followed
    by ReLU; the final feature_dim embedding has no ReLU (keeps sign info).
    proj_hidden=() is the original single-layer 8192 -> feature_dim.
    """

    def __init__(self, in_channels=3, feature_dim=128, proj_hidden=()):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        ]
        dims = [512 * 4 * 4] + list(proj_hidden) + [feature_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)
        self.apply(initialize_weights_xavier)

    def forward(self, image):
        return self.encoder(image)


class CLRNet18VisualEncoder(BaseNetwork):
    """CLRNet ResNet18 backbone pretrained on CULane lane detection.
    Input:  (B, 3, 64, 64) float32 [0,1]
    Output: (B, 128)
    """

    CLRNET_PTH = "C:/Users/18511/.cache/torch/hub/checkpoints/culane_r18.pth"

    def __init__(self, in_channels=3, feature_dim=128):
        super().__init__()
        import torchvision.models as models

        # Build ResNet18, load CLRNet backbone weights
        model = models.resnet18(pretrained=False)
        ckpt = torch.load(self.CLRNET_PTH, map_location="cpu")
        clr_state = ckpt['net']  # wrapped dict with 'module.backbone.model.' prefix
        prefix = 'module.backbone.model.'
        r18_state = {k[len(prefix):]: v for k, v in clr_state.items()
                     if k.startswith(prefix)}
        result = model.load_state_dict(r18_state, strict=False)
        if result.missing_keys:
            import logging
            logging.getLogger(__name__).warning(
                f"CLRNet18: {len(result.missing_keys)} missing keys! "
                f"First 5: {result.missing_keys[:5]}")
        if result.unexpected_keys:
            import logging
            logging.getLogger(__name__).warning(
                f"CLRNet18: {len(result.unexpected_keys)} unexpected keys. "
                f"First 5: {result.unexpected_keys[:5]}")

        # Strip classification head, keep conv layers → (B, 512, 2, 2) for 64×64
        self.features = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze only conv1+bn1 (ImageNet low-level filters), train layer1-4 + FC.
        # Unfreezing layer1 lets it adapt CULane edge detectors to AC lighting/viewpoint.
        for name, p in self.features.named_parameters():
            p.requires_grad_(not (name.startswith('0') or name.startswith('1')))
        # Keep frozen bn1 in eval mode so running_mean/var don't drift.
        # Otherwise the pretrained conv1 filters see mismatched normalization.
        self.features[1].eval()  # bn1

        self.fc = nn.Sequential(nn.Linear(512, feature_dim), nn.ReLU())

        # ImageNet normalization
        self.register_buffer("_norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self._norm_mean) / self._norm_std
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class VGG16VisualEncoder(BaseNetwork):
    """VGG16 pretrained backbone — ablation experiment, NOT paper spec.
    Input:  (B, 3, 64, 64) float32 [0,1]
    Output: (B, 128)
    Weights loaded from local vgg16-397923af.pth; no network access.
    """

    VGG16_PTH = "C:/Users/18511/.cache/torch/hub/checkpoints/vgg16-397923af.pth"

    def __init__(self, in_channels=3, feature_dim=128):
        super().__init__()
        import torchvision.models as models

        # Build VGG16 from scratch, load local weights
        vgg = models.vgg16(pretrained=False)
        state_dict = torch.load(self.VGG16_PTH, map_location="cpu")
        vgg.load_state_dict(state_dict, strict=True)

        self.features = vgg.features[:30]  # drop last MaxPool → 4×4 spatial
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze blocks 1-3, train blocks 4-5 (features[17:] now has no final pool)
        for i, p in enumerate(self.features):
            p.requires_grad_(i >= 17)

        self.fc = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.ReLU()
        )

        # ImageNet normalization (registered so .to(device) moves them)
        self.register_buffer("_norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self._norm_mean) / self._norm_std
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class MobileNetV2VisualEncoder(BaseNetwork):
    """MobileNetV2 pretrained backbone — lightweight, 2.2M params, 64×64 compatible.
    Input:  (B, 3, 64, 64) float32 [0,1]
    Output: (B, 128)
    """

    MOBILENET_PTH = "C:/Users/18511/.cache/torch/hub/checkpoints/mobilenet_v2-b0353104.pth"

    def __init__(self, in_channels=3, feature_dim=128):
        super().__init__()
        import torchvision.models as models

        model = models.mobilenet_v2(pretrained=False)
        model.load_state_dict(torch.load(self.MOBILENET_PTH, map_location="cpu"), strict=True)

        self.features = model.features  # Sequential[19], output (B, 1280, 2, 2) for 64×64
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze first 14 of 19 layers, train last 5 + FC
        for i, p in enumerate(self.features):
            p.requires_grad_(i >= 14)
        # Keep frozen BN layers in eval mode so running stats don't drift.
        for i in range(14):
            self.features[i].eval()

        self.fc = nn.Sequential(
            nn.Linear(1280, feature_dim),
            nn.ReLU()
        )

        # ImageNet normalization (same as VGG16)
        self.register_buffer("_norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image - self._norm_mean) / self._norm_std
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class StateActionFunction(BaseNetwork):

    def __init__(self, state_dim, action_dim, hidden_units=[256, 256]):
        super().__init__()

        self.net = create_linear_network(
            input_dim=state_dim+action_dim,
            output_dim=1,
            hidden_units=hidden_units)

    def forward(self, x):
        return self.net(x)

class StateActionFunction_DDPG(BaseNetwork):
    def __init__(self, state_dim, action_dim, hidden_units=[256, 256]):
        super().__init__()

        self.net = create_linear_network(
            input_dim=state_dim + action_dim,
            output_dim=1,
            hidden_units=hidden_units
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)  # 拼接 state 和 action
        return self.net(x)



class TwinnedStateActionFunction(BaseNetwork):

    def __init__(self, state_dim, action_dim, hidden_units=[256, 256]):
        super().__init__()

        self.net1 = StateActionFunction(state_dim, action_dim, hidden_units)
        self.net2 = StateActionFunction(state_dim, action_dim, hidden_units)

    def forward(self, states, actions):
        assert states.dim() == 2 and actions.dim() == 2

        x = torch.cat([states, actions], dim=1)
        value1 = self.net1(x)
        value2 = self.net2(x)
        return value1, value2


class GaussianPolicy(BaseNetwork):
    LOG_STD_MAX = 2
    LOG_STD_MIN = -20

    def __init__(self, proprio_dim, action_dim, hidden_units=[256, 256],
                 image_feature_dim=128, use_image=True,
                 visual_encoder_type="custom_cnn"):
        super().__init__()
        self._use_image = use_image

        if use_image:
            if visual_encoder_type == "vgg16_pretrained":
                self.visual_encoder = VGG16VisualEncoder(in_channels=3, feature_dim=image_feature_dim)
            elif visual_encoder_type == "mobilenet_v2_pretrained":
                self.visual_encoder = MobileNetV2VisualEncoder(in_channels=3, feature_dim=image_feature_dim)
            elif visual_encoder_type == "clrnet18_pretrained":
                self.visual_encoder = CLRNet18VisualEncoder(in_channels=3, feature_dim=image_feature_dim)
            elif visual_encoder_type == "phase1_pretrained":
                # proj_hidden MUST match the --proj used in
                # train_phase1_encoder_24d.py: '' -> (), '512' -> (512,),
                # '1024,256' -> (1024, 256); otherwise the strict load fails.
                self.visual_encoder = VisualEncoder(
                    in_channels=3, feature_dim=image_feature_dim,
                    proj_hidden=(512,))   # winner: 8192->512->128 (best val 0.1179)
                ckpt = torch.load("E:/ours4(tqc2) - 最终/phase1_encoder_24d_proj512.pth", map_location="cpu")
                state = {f"encoder.{k}": v for k, v in ckpt["encoder_state"].items()}
                self.visual_encoder.load_state_dict(state, strict=True)
                # Freeze conv layers (encoder.0/2/4/6), let the FC projection
                # head adapt to RL data. Phase1 data is mostly centered; RL
                # sees off-center states.
                for name, p in self.visual_encoder.named_parameters():
                    is_conv = any(name.startswith(f"encoder.{i}.") for i in (0, 2, 4, 6))
                    p.requires_grad = not is_conv
            else:
                self.visual_encoder = VisualEncoder(in_channels=3, feature_dim=image_feature_dim)
            mlp_input_dim = image_feature_dim + proprio_dim
        else:
            self.visual_encoder = None
            mlp_input_dim = proprio_dim

        # LayerNorm before MLP — prevents proprio (large magnitude) from
        # dominating visual features (~N(0,0.5) after ImageNet norm) at init.
        self.input_norm = nn.LayerNorm(mlp_input_dim) if use_image else nn.Identity()

        self.net = create_linear_network(
            input_dim=mlp_input_dim,
            output_dim=2 * action_dim,
            hidden_units=hidden_units)

    def forward(self, proprio, image=None):
        assert proprio.dim() == 2

        if self._use_image:
            assert image is not None, "image must be provided when use_image=True"
            h_i = self.visual_encoder(image)
            x = self.input_norm(torch.cat([h_i, proprio], dim=-1))
        else:
            x = proprio

        means, log_stds = torch.chunk(self.net(x), 2, dim=-1)
        log_stds = torch.clamp(
            log_stds, min=self.LOG_STD_MIN, max=self.LOG_STD_MAX)
        stds = log_stds.exp_()

        normals = Normal(means, stds)
        xs = normals.rsample()
        actions = torch.tanh(xs)

        log_probs = normals.log_prob(xs) - torch.log(1 - actions.pow(2) + 1e-6)
        entropies = -log_probs.sum(dim=1, keepdim=True)

        return actions, entropies, torch.tanh(means)


class DistributionalStateActionFunction(BaseNetwork):
    """
    Projects state-action pairs to a categorical distribution over atoms.
    """
    def __init__(self, state_dim, action_dim, num_atoms, hidden_units=[256, 256]):
        super().__init__()
        self.net = create_linear_network(
            input_dim=state_dim + action_dim,
            output_dim=num_atoms,
            hidden_units=hidden_units
        )

    def forward(self, states, actions):
        x = torch.cat([states, actions], dim=1)
        logits = self.net(x)
        probs = torch.softmax(logits, dim=-1)
        return probs


class TwinnedDistributionalStateActionFunction(BaseNetwork):
    def __init__(self, state_dim, action_dim, num_atoms, hidden_units=[256, 256]):
        super().__init__()
        self.dist1 = DistributionalStateActionFunction(state_dim, action_dim, num_atoms, hidden_units)
        self.dist2 = DistributionalStateActionFunction(state_dim, action_dim, num_atoms, hidden_units)

    def forward(self, states, actions):
        p1 = self.dist1(states, actions)
        p2 = self.dist2(states, actions)
        return p1, p2


#For TQC算法
class QuantileQFunction(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256]):
        super().__init__()
        self.num_quantiles = num_quantiles
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_units[0]),
            nn.ReLU(),
            nn.Linear(hidden_units[0], hidden_units[1]),
            nn.ReLU(),
            nn.Linear(hidden_units[1], num_quantiles)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.net(x)  # 输出 shape: [batch, num_quantiles]

#For TQC算法
class TwinnedQuantileCritic(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256]):
        super().__init__()
        self.q1 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)
        self.q2 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)

    def forward(self, state, action):
        q1 = self.q1(state, action)
        q2 = self.q2(state, action)
        return q1, q2