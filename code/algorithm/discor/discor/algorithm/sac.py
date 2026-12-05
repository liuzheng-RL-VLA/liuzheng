import os
import torch
from torch.optim import Adam

from .base import Algorithm
from discor.network import TwinnedStateActionFunction, GaussianPolicy
from discor.utils import disable_gradients, soft_update, update_params, \
    assert_action


import logging
logger = logging.getLogger(__name__)

class SAC(Algorithm):

    def __init__(self, actor_dim=None, critic_dim=None, action_dim=None,
                 state_dim=None, device=None, gamma=0.99, nstep=1,
                 policy_lr=0.0003, q_lr=0.0003, entropy_lr=0.0003,
                 policy_hidden_units=[256, 256], q_hidden_units=[256, 256],
                 target_update_coef=0.005, log_interval=10, seed=0,
                 use_image=True, image_feature_dim=128,
                 visual_encoder_type="custom_cnn"):
        # Support both old (state_dim) and new (actor_dim+critic_dim) calling conventions
        if actor_dim is None:
            actor_dim = state_dim
        if critic_dim is None:
            critic_dim = state_dim

        super().__init__(
            actor_dim, action_dim, device, gamma, nstep, log_interval, seed)

        self._actor_dim = actor_dim
        self._critic_dim = critic_dim
        self._action_dim = action_dim

        # Build networks.
        self._policy_net = GaussianPolicy(
            proprio_dim=actor_dim,
            action_dim=action_dim,
            hidden_units=policy_hidden_units,
            use_image=use_image,
            image_feature_dim=image_feature_dim,
            visual_encoder_type=visual_encoder_type,
        ).to(self._device)
        self._online_q_net = TwinnedStateActionFunction(
            state_dim=critic_dim,
            action_dim=action_dim,
            hidden_units=q_hidden_units
        ).to(self._device)
        self._target_q_net = TwinnedStateActionFunction(
            state_dim=critic_dim,
            action_dim=action_dim,
            hidden_units=q_hidden_units
        ).to(self._device).eval()

        # Copy parameters of the learning network to the target network.
        self._target_q_net.load_state_dict(self._online_q_net.state_dict())

        # Disable gradient calculations of the target network.
        disable_gradients(self._target_q_net)

        # Optimizers.
        self._policy_optim = Adam(filter(lambda p: p.requires_grad, self._policy_net.parameters()), lr=policy_lr)
        self._q_optim = Adam(self._online_q_net.parameters(), lr=q_lr)

        # Target entropy is -|A|.
        self._target_entropy = -float(action_dim)

        # We optimize log(alpha), instead of alpha.
        self._log_alpha = torch.zeros(
            1, device=self._device, requires_grad=True)
        self._alpha = self._log_alpha.detach().exp()
        self._alpha_optim = Adam([self._log_alpha], lr=entropy_lr)

        self._target_update_coef = target_update_coef
        self.update_entropy = True

    def explore(self, actor_obs):
        with torch.no_grad():
            action, entropies, _ = self._policy_forward(actor_obs)
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, entropies

    def exploit(self, actor_obs):
        with torch.no_grad():
            _, entropies, action = self._policy_forward(actor_obs)
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, entropies

    def _to_tensor(self, x):
        if not torch.is_tensor(x):
            return torch.tensor(x, dtype=torch.float, device=self._device).unsqueeze(0)
        x = x.to(dtype=torch.float, device=self._device)
        # add batch dim if missing: (N,)→(1,N) or (C,H,W)→(1,C,H,W)
        if x.dim() in (1, 3):
            x = x.unsqueeze(0)
        return x

    def _policy_forward(self, actor_obs):
        if isinstance(actor_obs, dict):
            return self._policy_net(actor_obs["proprio"], actor_obs.get("image"))
        else:
            return self._policy_net(actor_obs)

    def explore(self, actor_obs):
        with torch.no_grad():
            if isinstance(actor_obs, dict):
                p = self._to_tensor(actor_obs["proprio"])
                img = self._to_tensor(actor_obs["image"])
                action, entropies, _ = self._policy_net(p, img)
            else:
                p = self._to_tensor(actor_obs)
                action, entropies, _ = self._policy_net(p)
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
                p = self._to_tensor(actor_obs)
                _, entropies, action = self._policy_net(p)
        action = action.cpu().numpy()[0]
        assert_action(action)
        return action, entropies

    def update_target_networks(self):
        soft_update(
            self._target_q_net, self._online_q_net, self._target_update_coef)

    def update_online_networks(self, batch, writer, update_policy=True):
        self._learning_steps += 1
        actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones = batch
        stats = None
        if update_policy:
            stats = self.update_policy_and_entropy(actor_obs, critic_obs, writer)
        self.update_q_functions(critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones, writer)
        return stats

    def update_policy_and_entropy(self, actor_obs, critic_obs, writer):
        # Update policy.
        policy_loss, entropies = self.calc_policy_loss(actor_obs, critic_obs)
        self._policy_optim.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._policy_net.parameters(), 10.0)
        self._policy_optim.step()
        entropies = entropies.detach()  # detach AFTER backward

        # Update the entropy coefficient.
        entropy_loss = 0.
        if self.update_entropy:
            entropy_loss = self.calc_entropy_loss(entropies)
            update_params(self._alpha_optim, entropy_loss)
            entropy_loss = entropy_loss.detach().item()
        self._alpha = self._log_alpha.detach().exp()

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar(
                'loss/policy', policy_loss.detach().item(),
                self._learning_steps)
            writer.add_scalar(
                'loss/entropy', entropy_loss,
                self._learning_steps)
            writer.add_scalar(
                'stats/alpha', self._alpha.item(),
                self._learning_steps)
            writer.add_scalar(
                'stats/entropy', entropies.detach().mean().item(),
                self._learning_steps)

            return {"policy_loss": policy_loss.detach().item(),
                    "entropy_loss": entropy_loss,
                    "alpha": self._alpha.item(), "entropy": entropies.detach().mean().item()}

    def calc_policy_loss(self, actor_obs, critic_obs):
        # Sample actions from current policy using actor_obs only.
        if isinstance(actor_obs, dict):
            sampled_actions, entropies, _ = self._policy_net(actor_obs["proprio"], actor_obs["image"])
        else:
            sampled_actions, entropies, _ = self._policy_net(actor_obs)

        # Evaluate actions with Critic using critic_obs (includes privileged info).
        qs1, qs2 = self._online_q_net(critic_obs, sampled_actions)
        qs = torch.min(qs1, qs2)

        # Policy objective is maximization of (Q + alpha * entropy).
        assert qs.shape == entropies.shape
        policy_loss = torch.mean((- qs - self._alpha * entropies))

        return policy_loss, entropies  # detach in caller AFTER backward

    def calc_entropy_loss(self, entropies):
        assert not entropies.requires_grad
        entropy_loss = -torch.mean(
            self._log_alpha * (self._target_entropy - entropies))
        return entropy_loss

    def update_q_functions(self, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones, writer, imp_ws1=None, imp_ws2=None):
        # Calculate current and target Q values.
        curr_qs1, curr_qs2 = self.calc_current_qs(critic_obs, actions)
        target_qs = self.calc_target_qs(rewards, next_actor_obs, next_critic_obs, dones)

        # Update Q functions.
        q_loss, mean_q1, mean_q2 = \
            self.calc_q_loss(curr_qs1, curr_qs2, target_qs, imp_ws1, imp_ws2)
        update_params(self._q_optim, q_loss)

        if self._learning_steps % self._log_interval == 0:
            writer.add_scalar(
                'loss/Q', q_loss.detach().item(),
                self._learning_steps)
            writer.add_scalar(
                'stats/mean_Q1', mean_q1, self._learning_steps)
            writer.add_scalar(
                'stats/mean_Q2', mean_q2, self._learning_steps)

        return curr_qs1.detach(), curr_qs2.detach(), target_qs

    def calc_current_qs(self, critic_obs, actions):
        curr_qs1, curr_qs2 = self._online_q_net(critic_obs, actions)
        return curr_qs1, curr_qs2

    def calc_target_qs(self, rewards, next_actor_obs, next_critic_obs, dones):
        with torch.no_grad():
            if isinstance(next_actor_obs, dict):
                next_actions, next_entropies, _ = self._policy_net(next_actor_obs["proprio"], next_actor_obs["image"])
            else:
                next_actions, next_entropies, _ = self._policy_net(next_actor_obs)
            next_qs1, next_qs2 = self._target_q_net(next_critic_obs, next_actions)
            next_qs = \
                torch.min(next_qs1, next_qs2) + self._alpha * next_entropies

        assert rewards.shape == next_qs.shape
        target_qs = rewards + (1.0 - dones) * self._discount * next_qs
        return target_qs

    def calc_q_loss(self, curr_qs1, curr_qs2, target_qs, imp_ws1=None,
                    imp_ws2=None):
        assert curr_qs1.shape == target_qs.shape
        loss1 = (curr_qs1 - target_qs).pow_(2).mean()
        loss2 = (curr_qs2 - target_qs).pow_(2).mean()
        q_loss = loss1 + loss2
        return q_loss, curr_qs1.detach().mean().item(), curr_qs2.detach().mean().item()

    def save_models(self, save_dir):
        super().save_models(save_dir)
        self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
        self._online_q_net.save(os.path.join(save_dir, 'online_q_net.pth'))
        self._target_q_net.save(os.path.join(save_dir, 'target_q_net.pth'))

    def load_models(self, load_dir):
        self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
        self._online_q_net.load(os.path.join(load_dir, 'online_q_net.pth'))
        self._target_q_net.load(os.path.join(load_dir, 'target_q_net.pth'))