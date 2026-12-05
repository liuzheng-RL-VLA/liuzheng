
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
    def __init__(self, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_units[0]),
            nn.ReLU(),
            nn.Linear(hidden_units[0], hidden_units[1]),
            nn.ReLU(),
            nn.Linear(hidden_units[1], num_quantiles)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


class TwinnedQuantileCritic(nn.Module):
    def __init__(self, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256]):
        super().__init__()
        self.q1 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)
        self.q2 = QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)

    def forward(self, state, action):
        q1 = self.q1(state, action)
        q2 = self.q2(state, action)
        return q1, q2


class TQC_doubleQ(Algorithm):
    def __init__(self, state_dim, action_dim, device, gamma=0.99, nstep=1,
                 policy_lr=0.0003, q_lr=0.0003, entropy_lr=0.0003,
                 policy_hidden_units=[256, 256], q_hidden_units=[256, 256],
                 target_update_coef=0.005, log_interval=10, seed=0,
                 num_quantiles=25, top_quantiles_to_drop=5):
        super().__init__(state_dim, action_dim, device, gamma, nstep, log_interval, seed)

        self.num_quantiles = num_quantiles
        self.top_quantiles_to_drop = top_quantiles_to_drop

        self._policy_net = GaussianPolicy(state_dim, action_dim, policy_hidden_units).to(device)
        self._online_q_net = TwinnedQuantileCritic(state_dim, action_dim, num_quantiles, q_hidden_units).to(device)
        self._target_q_net = TwinnedQuantileCritic(state_dim, action_dim, num_quantiles, q_hidden_units).to(device).eval()

        self._target_q_net.load_state_dict(self._online_q_net.state_dict())
        disable_gradients(self._target_q_net)

        self._policy_optim = Adam(self._policy_net.parameters(), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        self._log_alpha = torch.zeros(1, device=device, requires_grad=True)
        self._alpha = self._log_alpha.detach().exp()
        self._alpha_optim = Adam([self._log_alpha], lr=entropy_lr)

        self._target_entropy = -float(action_dim)
        self._target_update_coef = target_update_coef
        self.update_entropy = True

    def explore(self, state):
        state = torch.tensor(state[None, ...].copy(), dtype=torch.float, device=self._device)
        with torch.no_grad():
            action, entropies, _ = self._policy_net(state)
        return action.cpu().numpy()[0], entropies

    def exploit(self, state):
        state = torch.tensor(state[None, ...].copy(), dtype=torch.float, device=self._device)
        with torch.no_grad():
            _, entropies, action = self._policy_net(state)
        return action.cpu().numpy()[0], entropies

    def update_target_networks(self):
        soft_update(self._target_q_net, self._online_q_net, self._target_update_coef)

    def update_online_networks(self, batch, writer):
        self._learning_steps += 1
        stats = self.update_policy_and_entropy(batch, writer)
        self.update_q_functions(batch, writer)
        return stats

    def update_policy_and_entropy(self, batch, writer):
        states, _, _, _, _ = batch
        policy_loss, entropies = self.calc_policy_loss(states)
        update_params(self._policy_optim, policy_loss)

        entropy_loss = 0.
        if self.update_entropy:
            entropy_loss = self.calc_entropy_loss(entropies)
            update_params(self._alpha_optim, entropy_loss)
            entropy_loss = entropy_loss.detach().item()
        self._alpha = self._log_alpha.detach().exp()

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/policy', policy_loss.item(), self._learning_steps)
            writer.add_scalar('loss/entropy', entropy_loss, self._learning_steps)
            writer.add_scalar('stats/alpha', self._alpha.item(), self._learning_steps)
            writer.add_scalar('stats/entropy', entropies.mean().item(), self._learning_steps)

        return {
            "policy_loss": policy_loss.item(),
            "entropy_loss": entropy_loss,
            "alpha": self._alpha.item(),
            "entropy": entropies.mean().item()
        }

    def calc_policy_loss(self, states):
        sampled_actions, entropies, _ = self._policy_net(states)
        q1, q2 = self._online_q_net(states, sampled_actions)
        min_q = torch.min(q1, q2).mean(dim=1, keepdim=True)
        policy_loss = torch.mean(-min_q - self._alpha * entropies)
        return policy_loss, entropies.detach()

    def calc_entropy_loss(self, entropies):
        return -torch.mean(self._log_alpha * (self._target_entropy - entropies))

    def calc_target_qs(self, rewards, next_states, dones):
        with torch.no_grad():
            next_actions, next_entropies, _ = self._policy_net(next_states)
            q1_next, q2_next = self._target_q_net(next_states, next_actions)
            all_quantiles = torch.cat([q1_next, q2_next], dim=1)
            sorted_quantiles, _ = torch.sort(all_quantiles, dim=1)
            truncated = sorted_quantiles[:, :-self.top_quantiles_to_drop]
            target_q = truncated.mean(dim=1, keepdim=True) + self._alpha * next_entropies
            return rewards + (1.0 - dones) * self._discount * target_q

    def update_q_functions(self, batch, writer):
        states, actions, rewards, next_states, dones = batch
        q1, q2 = self._online_q_net(states, actions)
        target_q = self.calc_target_qs(rewards, next_states, dones)
        loss = self.calc_q_loss(q1, q2, target_q)
        update_params(self._q_optim, loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/Q', loss.item(), self._learning_steps)

        return q1.detach(), q2.detach(), target_q

    def calc_q_loss(self, q1, q2, target):
        N = q1.size(1)
        target = target.expand(-1, N).detach()
        tau = torch.linspace(0.5 / N, 1 - 0.5 / N, N).to(q1.device).view(1, -1)

        def quantile_huber_loss(pred, target):
            td = target - pred
            huber = F.smooth_l1_loss(pred, target, reduction='none')
            weight = torch.abs(tau - (td < 0).float())
            return (weight * huber).sum(dim=1).mean()

        return quantile_huber_loss(q1, target) + quantile_huber_loss(q2, target)

    def save_models(self, save_dir):
        super().save_models(save_dir)
        self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
        torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
        torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
        self._online_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'online_q_net.pth')))
        self._target_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'target_q_net.pth')))


