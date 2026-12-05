import os
import torch
from torch.optim import Adam
import torch.nn as nn
from .base import Algorithm
from discor.network import TwinnedStateActionFunction, GaussianPolicy,create_linear_network
from discor.utils import disable_gradients, soft_update, update_params, \
    assert_action


import logging
logger = logging.getLogger(__name__)

class DDPG1(Algorithm):
    def __init__(self, state_dim, action_dim, device, gamma=0.99, nstep=1,
                 policy_lr=0.0003, q_lr=0.0003,
                 policy_hidden_units=[256, 256], q_hidden_units=[256, 256],
                 target_update_coef=0.005, log_interval=10, seed=0):
        super().__init__(
            state_dim, action_dim, device, gamma, nstep, log_interval, seed)

        # Build networks
        self._policy_net = create_linear_network(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_units=policy_hidden_units,
            output_activation=nn.Tanh()
        ).to(self._device)

        self._target_policy_net = create_linear_network(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_units=policy_hidden_units,
            output_activation=nn.Tanh()
        ).to(self._device)

        self._online_q_net = TwinnedStateActionFunction(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_units=q_hidden_units
        ).to(self._device)

        self._target_q_net = TwinnedStateActionFunction(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_units=q_hidden_units
        ).to(self._device)

        self._target_policy_net.load_state_dict(self._policy_net.state_dict())
        self._target_q_net.load_state_dict(self._online_q_net.state_dict())

        disable_gradients(self._target_policy_net)
        disable_gradients(self._target_q_net)

        self._policy_optim = Adam(self._policy_net.parameters(), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        self._target_update_coef = target_update_coef

    def explore(self, state):
        state = torch.tensor(state[None, ...], dtype=torch.float32, device=self._device)
        with torch.no_grad():
            action = self._policy_net(state)
        noise = torch.randn_like(action) * 0.1  # 添加噪声
        action = (action + noise).clamp(-1.0, 1.0)
        return action.cpu().numpy()[0], None

    def exploit(self, state):
        state = torch.tensor(state[None, ...], dtype=torch.float32, device=self._device)
        with torch.no_grad():
            action = self._policy_net(state)
        return action.cpu().numpy()[0], None

    def update_target_networks(self):
        soft_update(self._target_q_net, self._online_q_net, self._target_update_coef)
        soft_update(self._target_policy_net, self._policy_net, self._target_update_coef)

    def update_online_networks(self, batch, writer):
        self._learning_steps += 1
        q_loss, mean_q1, mean_q2 = self.update_q_functions(batch, writer)
        policy_loss = self.update_policy(batch, writer)
        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss.item(),
            "mean_q1": mean_q1,
            "mean_q2": mean_q2
        }

    def update_q_functions(self, batch, writer):
        states, actions, rewards, next_states, dones = batch

        with torch.no_grad():
            next_actions = self._target_policy_net(next_states)
            next_q1, next_q2 = self._target_q_net(next_states, next_actions)
            next_q = torch.min(next_q1, next_q2)
            target_qs = rewards + (1.0 - dones) * self._discount * next_q

        curr_q1, curr_q2 = self._online_q_net(states, actions)
        q1_loss = (curr_q1 - target_qs).pow(2).mean()
        q2_loss = (curr_q2 - target_qs).pow(2).mean()
        q_loss = q1_loss + q2_loss

        update_params(self._q_optim, q_loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/Q', q_loss.item(), self._learning_steps)

        return q_loss, curr_q1.mean().item(), curr_q2.mean().item()

    def update_policy(self, batch, writer):
        states, _, _, _, _ = batch
        pred_actions = self._policy_net(states)
        q1, q2 = self._online_q_net(states, pred_actions)
        q = torch.min(q1, q2)
        policy_loss = -q.mean()
        update_params(self._policy_optim, policy_loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar('loss/policy', policy_loss.item(), self._learning_steps)
        return policy_loss

    def save_models(self, save_dir):
        super().save_models(save_dir)
        torch.save(self._policy_net.state_dict(), os.path.join(save_dir, 'policy_net.pth'))
        torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
        torch.save(self._target_policy_net.state_dict(), os.path.join(save_dir, 'target_policy_net.pth'))
        torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load_state_dict(torch.load(os.path.join(load_dir, 'policy_net.pth')))
        self._online_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'online_q_net.pth')))
        self._target_policy_net.load_state_dict(torch.load(os.path.join(load_dir, 'target_policy_net.pth')))
        self._target_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'target_q_net.pth')))
