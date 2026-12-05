"""QR-SAC (Quantile Regression Soft Actor-Critic) — paper spec for visual asymmetric."""
import os
import torch
import torch.nn as nn
from torch.optim import Adam

from .base import Algorithm
from discor.network import GaussianPolicy
from discor.utils import disable_gradients, soft_update, update_params, assert_action


def quantile_huber_loss(pred_quantiles, target_quantiles, taus, kappa=1.0):
    """pred/target: [B, N], taus: [N]"""
    N = pred_quantiles.shape[1]
    td_error = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)
    abs_td = td_error.abs()
    huber = torch.where(abs_td <= kappa, 0.5 * td_error.pow(2),
                        kappa * (abs_td - 0.5 * kappa))
    indicator = (td_error.detach() < 0).float()
    rho = (taus.view(1, N, 1) - indicator).abs()
    return (rho * huber).mean()


class QuantileQFunction(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=32, hidden_units=None):
        super().__init__()
        if hidden_units is None:
            hidden_units = [256, 256, 256]
        layers = []
        in_dim = state_dim + action_dim
        for h in hidden_units:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, num_quantiles))
        self.net = nn.Sequential(*layers)

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))


class TwinnedQuantileQFunction(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=32, hidden_units=None):
        super().__init__()
        self.q1 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)
        self.q2 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)

    def forward(self, state, action):
        return self.q1(state, action), self.q2(state, action)


class QRSAC(Algorithm):
    """QR-SAC: asymmetric Actor-Critic with quantile distributional Critic."""

    def __init__(self, actor_dim=None, critic_dim=None, action_dim=None,
                 state_dim=None, device=None, gamma=0.9896, nstep=7,
                 policy_lr=2.5e-5, q_lr=2.5e-5, entropy_lr=2.5e-5,
                 policy_hidden_units=None, q_hidden_units=None,
                 target_update_coef=0.005, log_interval=10, seed=0,
                 use_image=True, image_feature_dim=128,
                 num_quantiles=32, kappa=1.0,
                 visual_encoder_type="custom_cnn",
                 fixed_alpha=None):
        if actor_dim is None:
            actor_dim = state_dim
        if critic_dim is None:
            critic_dim = state_dim
        if policy_hidden_units is None:
            policy_hidden_units = [256, 256, 256]
        if q_hidden_units is None:
            q_hidden_units = [256, 256, 256]

        super().__init__(actor_dim, action_dim, device, gamma, nstep, log_interval, seed)

        self._actor_dim = actor_dim
        self._critic_dim = critic_dim
        self._action_dim = action_dim
        self._num_quantiles = num_quantiles
        self._kappa = kappa

        self._policy_net = GaussianPolicy(
            proprio_dim=actor_dim, action_dim=action_dim,
            hidden_units=policy_hidden_units, use_image=use_image,
            image_feature_dim=image_feature_dim,
            visual_encoder_type=visual_encoder_type).to(self._device)

        self._online_q_net = TwinnedQuantileQFunction(
            critic_dim, action_dim, num_quantiles, q_hidden_units).to(self._device)
        self._target_q_net = TwinnedQuantileQFunction(
            critic_dim, action_dim, num_quantiles, q_hidden_units).to(self._device).eval()
        self._target_q_net.load_state_dict(self._online_q_net.state_dict())
        disable_gradients(self._target_q_net)

        self._policy_optim = Adam(filter(lambda p: p.requires_grad, self._policy_net.parameters()), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        # Paper Table 4: fixed alpha=0.01. When set, skip auto-tuning.
        if fixed_alpha is not None:
            self._alpha = torch.tensor(fixed_alpha, device=self._device)
            self._alpha_optim = None
            self.update_entropy = False
        else:
            self._log_alpha = torch.zeros(1, device=self._device, requires_grad=True)
            self._alpha = self._log_alpha.detach().exp()
            self._alpha_optim = Adam([self._log_alpha], lr=entropy_lr)
            self.update_entropy = True

        self._target_update_coef = target_update_coef
        self._target_entropy = -float(action_dim)
        self._log_interval = log_interval
        self._taus = (torch.arange(num_quantiles, dtype=torch.float, device=self._device) + 0.5) / num_quantiles

    # --- policy / explore / exploit ---

    def _policy_forward(self, actor_obs):
        if isinstance(actor_obs, dict):
            return self._policy_net(actor_obs["proprio"], actor_obs.get("image"))
        return self._policy_net(actor_obs)

    def explore(self, actor_obs):
        with torch.no_grad():
            if isinstance(actor_obs, dict):
                p = self._to_tensor(actor_obs["proprio"])
                img = self._to_tensor(actor_obs["image"])
                action, entropies, _ = self._policy_net(p, img)
            else:
                action, entropies, _ = self._policy_net(self._to_tensor(actor_obs))
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, entropies

    def exploit(self, actor_obs):
        with torch.no_grad():
            if isinstance(actor_obs, dict):
                p = self._to_tensor(actor_obs["proprio"])
                img = self._to_tensor(actor_obs["image"])
                _, entropies, action = self._policy_net(p, img)
            else:
                _, entropies, action = self._policy_net(self._to_tensor(actor_obs))
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, entropies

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

    def update_online_networks(self, batch, writer):
        self._learning_steps += 1
        actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones = batch
        stats = self.update_policy_and_entropy(actor_obs, critic_obs, writer)
        self.update_q_functions(critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones, writer)
        return stats

    def update_policy_and_entropy(self, actor_obs, critic_obs, writer):
        policy_loss, entropies = self.calc_policy_loss(actor_obs, critic_obs)
        self._policy_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._policy_net.parameters(), 10.0)
        self._policy_optim.step()
        entropies = entropies.detach()  # detach AFTER backward so entropy grad flows to policy
        entropy_loss = 0.
        if self.update_entropy:
            entropy_loss = self.calc_entropy_loss(entropies)
            update_params(self._alpha_optim, entropy_loss)
            entropy_loss = entropy_loss.detach().item()
            self._alpha = self._log_alpha.detach().exp()
        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/policy', policy_loss.detach().item(), self._learning_steps)
            writer.add_scalar('loss/entropy', entropy_loss, self._learning_steps)
            writer.add_scalar('stats/alpha', self._alpha.item(), self._learning_steps)
            writer.add_scalar('stats/entropy', entropies.detach().mean().item(), self._learning_steps)
        return {"policy_loss": policy_loss.detach().item(), "entropy_loss": entropy_loss,
                "alpha": self._alpha.item(), "entropy": entropies.detach().mean().item()}

    def calc_policy_loss(self, actor_obs, critic_obs):
        if isinstance(actor_obs, dict):
            sampled_actions, entropies, _ = self._policy_net(actor_obs["proprio"], actor_obs["image"])
        else:
            sampled_actions, entropies, _ = self._policy_net(actor_obs)
        z1, z2 = self._online_q_net(critic_obs, sampled_actions)
        q1 = z1.mean(dim=1, keepdim=True)
        q2 = z2.mean(dim=1, keepdim=True)
        qs = torch.min(q1, q2)
        policy_loss = torch.mean(-qs - self._alpha * entropies)
        return policy_loss, entropies

    def calc_entropy_loss(self, entropies):
        assert not entropies.requires_grad
        return -torch.mean(self._log_alpha * (self._target_entropy - entropies))

    def update_q_functions(self, critic_obs, actions, rewards,
                           next_actor_obs, next_critic_obs, dones, writer):
        curr_z1, curr_z2 = self._online_q_net(critic_obs, actions)
        target_z = self.calc_target_quantiles(rewards, next_actor_obs, next_critic_obs, dones)
        q_loss = (quantile_huber_loss(curr_z1, target_z, self._taus, self._kappa)
                  + quantile_huber_loss(curr_z2, target_z, self._taus, self._kappa))
        self._q_optim.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._online_q_net.parameters(), 10.0)  # paper Table 4
        self._q_optim.step()
        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/Q', q_loss.detach().item(), self._learning_steps)
            writer.add_scalar('stats/mean_Q1', curr_z1.detach().mean().item(), self._learning_steps)
            writer.add_scalar('stats/mean_Q2', curr_z2.detach().mean().item(), self._learning_steps)

    def calc_target_quantiles(self, rewards, next_actor_obs, next_critic_obs, dones):
        with torch.no_grad():
            if isinstance(next_actor_obs, dict):
                next_actions, next_entropies, _ = self._policy_net(
                    next_actor_obs["proprio"], next_actor_obs["image"])
            else:
                next_actions, next_entropies, _ = self._policy_net(next_actor_obs)
            tz1, tz2 = self._target_q_net(next_critic_obs, next_actions)
            m1, m2 = tz1.mean(dim=1, keepdim=True), tz2.mean(dim=1, keepdim=True)
            mask = (m1 <= m2).float()
            target_z = mask * tz1 + (1 - mask) * tz2
            target_z = target_z + self._alpha * next_entropies  # encourage exploration
        rewards = rewards.view(-1, 1)
        dones = dones.view(-1, 1)
        target_z = rewards + (1.0 - dones) * self._discount * target_z
        return target_z

    def save_models(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
        torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
        torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
        self._online_q_net.load_state_dict(
            torch.load(os.path.join(load_dir, 'online_q_net.pth'), map_location=self._device))
        self._target_q_net.load_state_dict(
            torch.load(os.path.join(load_dir, 'target_q_net.pth'), map_location=self._device))
