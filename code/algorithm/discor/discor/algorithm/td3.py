"""TD3 for visual asymmetric Actor-Critic."""
import os
import torch
import torch.nn as nn
from torch.optim import Adam

from .base import Algorithm
from discor.network import GaussianPolicy, TwinnedStateActionFunction
from discor.utils import disable_gradients, soft_update, update_params, assert_action

import logging
logger = logging.getLogger(__name__)


class TD3(Algorithm):
    def __init__(self, actor_dim=None, critic_dim=None, action_dim=None,
                 state_dim=None, device=None,
                 gamma=0.99, nstep=1,
                 policy_lr=0.0003, q_lr=0.0003,
                 policy_hidden_units=None, q_hidden_units=None,
                 target_update_coef=0.005,
                 target_policy_noise=0.1,
                 target_noise_clip=0.25,
                 policy_delay=2,
                 log_interval=10, seed=0,
                 use_image=True, image_feature_dim=128,
                 visual_encoder_type="custom_cnn"):
        if actor_dim is None:
            actor_dim = state_dim
        if critic_dim is None:
            critic_dim = state_dim
        if policy_hidden_units is None:
            policy_hidden_units = [256, 256]
        if q_hidden_units is None:
            q_hidden_units = [256, 256]

        super().__init__(actor_dim, action_dim, device, gamma, nstep, log_interval, seed)

        self._actor_dim = actor_dim
        self._critic_dim = critic_dim
        self._action_dim = action_dim

        # Build policy with visual encoder — determistic output (use tanh_mean)
        self._policy_net = GaussianPolicy(
            proprio_dim=actor_dim, action_dim=action_dim,
            hidden_units=policy_hidden_units, use_image=use_image,
            image_feature_dim=image_feature_dim,
            visual_encoder_type=visual_encoder_type).to(self._device)

        # Target policy — separate instance for TD3 stability
        self._target_policy_net = GaussianPolicy(
            proprio_dim=actor_dim, action_dim=action_dim,
            hidden_units=policy_hidden_units, use_image=use_image,
            image_feature_dim=image_feature_dim,
            visual_encoder_type=visual_encoder_type).to(self._device).eval()
        self._target_policy_net.load_state_dict(self._policy_net.state_dict())
        disable_gradients(self._target_policy_net)

        # Twin Q networks
        self._online_q_net = TwinnedStateActionFunction(
            state_dim=critic_dim, action_dim=action_dim,
            hidden_units=q_hidden_units).to(self._device)
        self._target_q_net = TwinnedStateActionFunction(
            state_dim=critic_dim, action_dim=action_dim,
            hidden_units=q_hidden_units).to(self._device).eval()
        self._target_q_net.load_state_dict(self._online_q_net.state_dict())
        disable_gradients(self._target_q_net)

        self._policy_optim = Adam(
            filter(lambda p: p.requires_grad, self._policy_net.parameters()), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        self._target_update_coef = target_update_coef
        self._target_policy_noise = target_policy_noise
        self._target_noise_clip = target_noise_clip
        self._policy_delay = policy_delay

    # --- explore / exploit ---
    def _get_deterministic_action(self, actor_obs):
        """Returns tanh(mean) from GaussianPolicy — the determistic action."""
        if isinstance(actor_obs, dict):
            p = self._to_tensor(actor_obs["proprio"])
            img = self._to_tensor(actor_obs["image"])
            _, _, action = self._policy_net(p, img)  # 3rd output = tanh(mean)
        else:
            _, _, action = self._policy_net(self._to_tensor(actor_obs))
        return action

    def explore(self, actor_obs):
        with torch.no_grad():
            action = self._get_deterministic_action(actor_obs)
            noise = torch.randn_like(action) * 0.15
            action = (action + noise).clamp(-1.0, 1.0)
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, torch.tensor(0.0, device=self._device)

    def exploit(self, actor_obs):
        with torch.no_grad():
            action = self._get_deterministic_action(actor_obs)
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, torch.tensor(0.0, device=self._device)

    def _to_tensor(self, x):
        if not torch.is_tensor(x):
            return torch.tensor(x, dtype=torch.float, device=self._device).unsqueeze(0)
        x = x.to(dtype=torch.float, device=self._device)
        if x.dim() in (1, 3):
            x = x.unsqueeze(0)
        return x

    # --- update ---
    def update_target_networks(self):
        soft_update(self._target_q_net, self._online_q_net, self._target_update_coef)
        soft_update(self._target_policy_net, self._policy_net, self._target_update_coef)

    def update_online_networks(self, batch, writer):
        self._learning_steps += 1
        actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones = batch
        stats = {}

        q_loss, mean_q1, mean_q2 = self.update_q_functions(
            critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones, writer)
        stats.update({"q_loss": q_loss.item(), "mean_q1": mean_q1, "mean_q2": mean_q2})

        if self._learning_steps % self._policy_delay == 0:
            policy_loss = self.update_policy(actor_obs, critic_obs, writer)
            stats["policy_loss"] = policy_loss.item()

        return stats

    def update_q_functions(self, critic_obs, actions, rewards,
                           next_actor_obs, next_critic_obs, dones, writer):
        with torch.no_grad():
            # Get next action from target policy
            if isinstance(next_actor_obs, dict):
                _, _, next_actions = self._target_policy_net(
                    next_actor_obs["proprio"], next_actor_obs["image"])
            else:
                _, _, next_actions = self._target_policy_net(next_actor_obs)

            # Target policy smoothing
            noise = torch.randn_like(next_actions) * self._target_policy_noise
            noise = noise.clamp(-self._target_noise_clip, self._target_noise_clip)
            next_actions = (next_actions + noise).clamp(-1.0, 1.0)

            next_q1, next_q2 = self._target_q_net(next_critic_obs, next_actions)
            next_q = torch.min(next_q1, next_q2)
            target_qs = rewards + (1.0 - dones) * self._discount * next_q

        curr_q1, curr_q2 = self._online_q_net(critic_obs, actions)
        q1_loss = (curr_q1 - target_qs).pow(2).mean()
        q2_loss = (curr_q2 - target_qs).pow(2).mean()
        q_loss = 0.5 * (q1_loss + q2_loss)

        update_params(self._q_optim, q_loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/Q', q_loss.item(), self._learning_steps)

        return q_loss, curr_q1.mean().item(), curr_q2.mean().item()

    def update_policy(self, actor_obs, critic_obs, writer):
        if isinstance(actor_obs, dict):
            h_i = self._policy_net.visual_encoder(actor_obs["image"])
            _, _, actions = self._policy_net(actor_obs["proprio"], actor_obs["image"])
        else:
            h_i = None
            _, _, actions = self._policy_net(actor_obs)
        q1, q2 = self._online_q_net(critic_obs, actions)
        q = torch.min(q1, q2)
        policy_loss = -q.mean()

        self._policy_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._policy_net.parameters(), 10.0)
        self._policy_optim.step()

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/policy', policy_loss.item(), self._learning_steps)
            # Encoder learning monitor — logged to console/log file
            ve = self._policy_net.visual_encoder
            fc_gn = 0.0; l4_gn = 0.0; feat_std = 0.0; mlp_gn = 0.0
            if hasattr(ve, 'fc') and ve.fc[0].weight.grad is not None:
                fc_gn = ve.fc[0].weight.grad.norm().item()
            for p in ve.parameters():
                if p.grad is not None:
                    gn = p.grad.norm().item()
                    if gn > l4_gn: l4_gn = gn
            if h_i is not None:
                feat_std = h_i.std(dim=0).mean().item()
            for layer in self._policy_net.net:
                if isinstance(layer, torch.nn.Linear) and layer.weight.grad is not None:
                    gn = layer.weight.grad.norm().item()
                    if gn > mlp_gn: mlp_gn = gn
            logger.info(f"[ENC] step={self._learning_steps} "
                        f"enc_grad={fc_gn:.6f}/{l4_gn:.6f} "
                        f"feat_std={feat_std:.4f} "
                        f"mlp_grad={mlp_gn:.6f} "
                        f"p_loss={policy_loss.item():.4f}")
            writer.add_scalar('grad/policy_mlp', mlp_gn, self._learning_steps)

        return policy_loss

    def save_models(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
        torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
        torch.save(self._target_policy_net.state_dict(), os.path.join(save_dir, 'target_policy_net.pth'))
        torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
        self._online_q_net.load_state_dict(
            torch.load(os.path.join(load_dir, 'online_q_net.pth'), map_location=self._device))
        self._target_policy_net.load_state_dict(
            torch.load(os.path.join(load_dir, 'target_policy_net.pth'), map_location=self._device))
        self._target_q_net.load_state_dict(
            torch.load(os.path.join(load_dir, 'target_q_net.pth'), map_location=self._device))
