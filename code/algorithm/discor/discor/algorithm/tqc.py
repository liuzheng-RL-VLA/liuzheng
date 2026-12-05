import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from .base import Algorithm
from discor.network import GaussianPolicy
from discor.utils import disable_gradients, soft_update, update_params, assert_action
import logging
logger = logging.getLogger(__name__)

class QuantileQFunction(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256, 256]):
        super().__init__()
        layers = []
        input_dim = state_dim + action_dim
        for hidden_dim in hidden_units:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, num_quantiles))
        self.net = nn.Sequential(*layers)
    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))

class QuantileEnsemble(nn.Module):
    def __init__(self, num_critics, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256, 256]):
        super().__init__()
        self.critics = nn.ModuleList([
            QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)
            for _ in range(num_critics)])
    def forward(self, state, action):
        return [c(state, action) for c in self.critics]

class TQC(Algorithm):
    def __init__(self, actor_dim=None, critic_dim=None, action_dim=None,
                 state_dim=None, device=None, gamma=0.99, nstep=1,
                 policy_lr=0.0003, q_lr=0.0003, entropy_lr=0.0003,
                 policy_hidden_units=[256, 256], q_hidden_units=[256, 256],
                 target_update_coef=0.005, log_interval=10, seed=0,
                 use_image=True, image_feature_dim=128,
                 visual_encoder_type="custom_cnn",
                 num_quantiles=25, top_quantiles_to_drop=5, num_critics=5):
        if actor_dim is None: actor_dim = state_dim
        if critic_dim is None: critic_dim = state_dim

        super().__init__(actor_dim, action_dim, device, gamma, nstep, log_interval, seed)

        self._top_quantiles_to_drop = top_quantiles_to_drop

        # Actor: same as asymmetric SAC
        self._policy_net = GaussianPolicy(
            proprio_dim=actor_dim, action_dim=action_dim,
            hidden_units=policy_hidden_units,
            use_image=use_image, image_feature_dim=image_feature_dim,
            visual_encoder_type=visual_encoder_type).to(self._device)

        # Critic: TQC quantile ensemble
        self._online_q_net = QuantileEnsemble(
            num_critics, critic_dim, action_dim, num_quantiles, q_hidden_units).to(self._device)
        self._target_q_net = QuantileEnsemble(
            num_critics, critic_dim, action_dim, num_quantiles, q_hidden_units).to(self._device).eval()

        self._target_q_net.load_state_dict(self._online_q_net.state_dict())
        disable_gradients(self._target_q_net)

        self._policy_optim = Adam(
            filter(lambda p: p.requires_grad, self._policy_net.parameters()), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        self._target_entropy = -float(action_dim)
        self._log_alpha = torch.zeros(1, device=self._device, requires_grad=True)
        self._alpha = self._log_alpha.detach().exp()
        self._alpha_optim = Adam([self._log_alpha], lr=entropy_lr)

        self._target_update_coef = target_update_coef
        self.update_entropy = True

    # --- explore/exploit: same as asymmetric SAC ---
    def _to_tensor(self, x):
        if not torch.is_tensor(x):
            return torch.tensor(x, dtype=torch.float, device=self._device).unsqueeze(0)
        x = x.to(dtype=torch.float, device=self._device)
        if x.dim() in (1, 3): x = x.unsqueeze(0)
        return x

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

    def update_target_networks(self):
        soft_update(self._target_q_net, self._online_q_net, self._target_update_coef)

    def update_online_networks(self, batch, writer, update_policy=True):
        self._learning_steps += 1
        actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones = batch
        stats = None
        if update_policy:
            stats = self.update_policy_and_entropy(actor_obs, critic_obs, writer)
        self.update_q_functions(critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones, writer)
        return stats

    def update_policy_and_entropy(self, actor_obs, critic_obs, writer):
        policy_loss, entropies = self.calc_policy_loss(actor_obs, critic_obs)
        self._policy_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._policy_net.parameters(), 10.0)
        self._policy_optim.step()
        entropies = entropies.detach()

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
            return {"policy_loss": policy_loss.detach().item(),
                    "entropy_loss": entropy_loss,
                    "alpha": self._alpha.item(),
                    "entropy": entropies.detach().mean().item()}

    def calc_policy_loss(self, actor_obs, critic_obs):
        if isinstance(actor_obs, dict):
            sampled_actions, entropies, _ = self._policy_net(actor_obs["proprio"], actor_obs["image"])
        else:
            sampled_actions, entropies, _ = self._policy_net(actor_obs)

        q_list = self._online_q_net(critic_obs, sampled_actions)
        all_q = torch.cat(q_list, dim=1)
        # TQC: drop the top-k quantiles before averaging (curbs overestimation).
        sorted_q, _ = torch.sort(all_q, dim=1)
        truncated_q = sorted_q[:, :-self._top_quantiles_to_drop]
        q = truncated_q.mean(dim=1, keepdim=True)

        policy_loss = torch.mean(-q - self._alpha * entropies)
        return policy_loss, entropies

    def calc_entropy_loss(self, entropies):
        assert not entropies.requires_grad
        return -torch.mean(self._log_alpha * (self._target_entropy - entropies))

    def update_q_functions(self, critic_obs, actions, rewards,
                           next_actor_obs, next_critic_obs, dones, writer):
        q_list = self._online_q_net(critic_obs, actions)
        target_q = self._calc_target(rewards, next_actor_obs, next_critic_obs, dones)
        q_loss = self._calc_q_loss(q_list, target_q)
        update_params(self._q_optim, q_loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/Q', q_loss.detach().item(), self._learning_steps)

    def _calc_target(self, rewards, next_actor_obs, next_critic_obs, dones):
        with torch.no_grad():
            if isinstance(next_actor_obs, dict):
                next_actions, next_entropies, _ = self._policy_net(
                    next_actor_obs["proprio"], next_actor_obs["image"])
            else:
                next_actions, next_entropies, _ = self._policy_net(next_actor_obs)
            tq_list = self._target_q_net(next_critic_obs, next_actions)
            all_tq = torch.cat(tq_list, dim=1)
            # same top-k truncation as policy loss
            sorted_tq, _ = torch.sort(all_tq, dim=1)
            truncated_tq = sorted_tq[:, :-self._top_quantiles_to_drop]
            next_q = truncated_tq.mean(dim=1, keepdim=True) + self._alpha * next_entropies

        assert rewards.shape == next_q.shape
        return rewards + (1.0 - dones) * self._discount * next_q

    def _calc_q_loss(self, q_list, target):
        N = q_list[0].size(1)
        target = target.expand(-1, N).detach()
        tau = torch.linspace(0.5 / N, 1 - 0.5 / N, N, device=target.device).view(1, -1)
        def quantile_huber(pred, tgt):
            td = tgt - pred
            huber = F.smooth_l1_loss(pred, tgt, reduction='none')
            weight = torch.abs(tau - (td < 0).float())
            return (weight * huber).sum(dim=1).mean()
        return sum(quantile_huber(q, target) for q in q_list) / len(q_list)

    def save_models(self, save_dir):
        super().save_models(save_dir)
        self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
        torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
        torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
        self._online_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'online_q_net.pth')))
        self._target_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'target_q_net.pth')))
