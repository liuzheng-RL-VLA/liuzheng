from collections import deque
import numpy as np
import torch
from gym.spaces import Dict

import logging
logger = logging.getLogger(__name__)


class NStepBuffer:
    def __init__(self, gamma=0.99, nstep=3):
        assert isinstance(gamma, float) and 0 < gamma < 1.0
        assert isinstance(nstep, int) and nstep > 0

        self._discounts = [gamma ** i for i in range(nstep)]
        self._nstep = nstep
        self.reset()

    def append(self, state, action, reward):
        self._states.append(state)
        self._actions.append(action)
        self._rewards.append(reward)

    def get(self):
        assert len(self._rewards) > 0

        state = self._states.popleft()
        action = self._actions.popleft()
        reward = self._nstep_reward()
        return state, action, reward

    def _nstep_reward(self):
        reward = np.sum([
            r * d for r, d in zip(self._rewards, self._discounts)])
        self._rewards.popleft()
        return reward

    def reset(self):
        self._states = deque(maxlen=self._nstep)
        self._actions = deque(maxlen=self._nstep)
        self._rewards = deque(maxlen=self._nstep)

    def is_empty(self):
        return len(self._rewards) == 0

    def is_full(self):
        return len(self._rewards) == self._nstep

    def __len__(self):
        return len(self._rewards)


class ReplayBuffer:
    def __init__(self, memory_size, observation_space, action_shape, gamma=0.99, nstep=1):
        assert isinstance(memory_size, int) and memory_size > 0
        assert isinstance(action_shape, tuple)
        assert isinstance(gamma, float) and 0 < gamma < 1.0
        assert isinstance(nstep, int) and nstep > 0

        self._memory_size = memory_size
        self._action_shape = action_shape
        self._gamma = gamma
        self._nstep = nstep

        actor_space = observation_space["actor"]
        critic_space = observation_space["critic"]

        self._has_image = isinstance(actor_space, Dict)
        if self._has_image:
            self._actor_image_shape = actor_space["image"].shape    # (3, 64, 64)
            self._actor_proprio_shape = actor_space["proprio"].shape  # (N,)
            self._actor_image_size = int(np.prod(self._actor_image_shape))
        else:
            self._actor_proprio_shape = actor_space.shape
        self._critic_shape = critic_space.shape

        self._reset()

    def _reset(self):
        self._n = 0
        self._p = 0

        self._actions = np.empty(
            (self._memory_size,) + self._action_shape, dtype=np.float32)
        self._rewards = np.empty((self._memory_size, 1), dtype=np.float32)
        self._dones = np.empty((self._memory_size, 1), dtype=np.float32)

        if self._has_image:
            self._actor_images = np.empty(
                (self._memory_size,) + self._actor_image_shape, dtype=np.uint8)
        else:
            self._actor_images = None

        self._actor_proprios = np.empty(
            (self._memory_size,) + self._actor_proprio_shape, dtype=np.float32)
        self._critic_obs = np.empty(
            (self._memory_size,) + self._critic_shape, dtype=np.float32)

        # No _next_* arrays — next_state is at (idx + nstep) % M.
        # Terminal transitions have done=1 so bootstrapped Q is masked out.
        # Saves 50% memory: 400K → ~6GB, 800K → ~12GB, 1M → ~15GB.

        if self._nstep != 1:
            self._nstep_buffer = NStepBuffer(self._gamma, self._nstep)
        logger.info(f"Replay buffer initialized for {self._memory_size} samples"
                    f"  has_image={self._has_image}")

    def _extract_actor(self, actor):
        if self._has_image:
            return actor["image"].copy(), actor["proprio"].copy()
        else:
            return None, actor.copy()

    def append(self, state, action, reward, next_state, terminated, episode_done=None):
        if self._nstep != 1:
            self._nstep_buffer.append(state, action, reward)
            if self._nstep_buffer.is_full():
                state, action, reward = self._nstep_buffer.get()
                self._append(state, action, reward, next_state, terminated)
            if terminated or episode_done:
                while not self._nstep_buffer.is_empty():
                    state, action, reward = self._nstep_buffer.get()
                    self._append(state, action, reward, next_state, terminated)
        else:
            self._append(state, action, reward, next_state, terminated)

    def _append(self, state, action, reward, next_state, done):
        # Only store current state. next_state = array at (idx + nstep) % M on sample.
        actor_img, actor_prop = self._extract_actor(state["actor"])

        if self._has_image:
            self._actor_images[self._p] = (actor_img * 255.0).astype(np.uint8)

        self._actor_proprios[self._p] = actor_prop
        self._critic_obs[self._p] = state["critic"]
        self._actions[self._p] = action
        self._rewards[self._p] = reward
        self._dones[self._p] = done

        self._n = min(self._n + 1, self._memory_size)
        self._p = (self._p + 1) % self._memory_size

    def sample(self, batch_size, device=torch.device('cpu')):
        assert isinstance(batch_size, int) and batch_size > 0
        # Exclude most recent nstep entries — their next state isn't stored yet.
        max_idx = self._n - self._nstep
        assert max_idx >= batch_size, \
            f"Not enough transitions: need {batch_size}, have {max_idx} (n={self._n}, nstep={self._nstep})"
        idxes = np.random.randint(low=0, high=max_idx, size=batch_size)
        return self._sample_batch(idxes, batch_size, device)

    def _sample_batch(self, idxes, batch_size, device):
        # next state sits at (idx + nstep) % M, not stored separately (see _reset note).
        next_idxes = (idxes + self._nstep) % self._memory_size

        actions = torch.tensor(self._actions[idxes], dtype=torch.float, device=device)
        rewards = torch.tensor(self._rewards[idxes], dtype=torch.float, device=device)
        dones = torch.tensor(self._dones[idxes], dtype=torch.float, device=device)

        actor_proprios = torch.tensor(self._actor_proprios[idxes], dtype=torch.float, device=device)
        next_actor_proprios = torch.tensor(self._actor_proprios[next_idxes], dtype=torch.float, device=device)
        critic_obs = torch.tensor(self._critic_obs[idxes], dtype=torch.float, device=device)
        next_critic_obs = torch.tensor(self._critic_obs[next_idxes], dtype=torch.float, device=device)

        if self._has_image:
            actor_images = torch.tensor(
                self._actor_images[idxes].astype(np.float32) / 255.0,
                dtype=torch.float, device=device)
            next_actor_images = torch.tensor(
                self._actor_images[next_idxes].astype(np.float32) / 255.0,
                dtype=torch.float, device=device)
            actor_obs = {"image": actor_images, "proprio": actor_proprios}
            next_actor_obs = {"image": next_actor_images, "proprio": next_actor_proprios}
        else:
            actor_obs = actor_proprios
            next_actor_obs = next_actor_proprios

        return actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones

    def __len__(self):
        return self._n


class EnsembleBuffer(ReplayBuffer):
    """
    Ensemble of an offline dataloader and an online replay buffer.
    """
    def __init__(self, memory_size, observation_space, action_shape, offline_buffer_size, gamma=0.99, nstep=1):
        self._offline = ReplayBuffer(offline_buffer_size, observation_space, action_shape, gamma, nstep)
        super().__init__(memory_size, observation_space, action_shape, gamma, nstep)
        self._online = False

    def online(self, enable):
        self._online = enable
        if enable:
            logger.info("Switching to Online buffer.")

    def append(self, state, action, reward, next_state, terminated, episode_done=None):
        if self._online:
            super().append(state, action, reward, next_state, terminated, episode_done)
        else:
            self._offline.append(state, action, reward, next_state, terminated, episode_done)

    def __len__(self):
        offline_len = len(self._offline)
        online_len = super().__len__()
        return offline_len + online_len

    def sample(self, batch_size, device=torch.device('cpu')):
        half = batch_size // 2
        # Exclude most recent nstep entries from each sub-buffer.
        off_max = max(1, len(self._offline) - self._offline._nstep)
        b0 = self._offline._sample_batch(
            np.random.randint(0, off_max, half), half, device)
        if self._online:
            on_max = max(1, super().__len__() - self._nstep)
            b1 = super()._sample_batch(
                np.random.randint(0, on_max, half), half, device)
        else:
            b1 = self._offline._sample_batch(
                np.random.randint(0, off_max, half), half, device)

        # b format: (actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones)
        if self._has_image:
            actor_obs = {"image": torch.cat([b0[0]["image"], b1[0]["image"]], dim=0),
                         "proprio": torch.cat([b0[0]["proprio"], b1[0]["proprio"]], dim=0)}
            next_actor_obs = {"image": torch.cat([b0[4]["image"], b1[4]["image"]], dim=0),
                              "proprio": torch.cat([b0[4]["proprio"], b1[4]["proprio"]], dim=0)}
        else:
            actor_obs = torch.cat([b0[0], b1[0]], dim=0)
            next_actor_obs = torch.cat([b0[4], b1[4]], dim=0)

        critic_obs = torch.cat([b0[1], b1[1]], dim=0)
        actions = torch.cat([b0[2], b1[2]], dim=0)
        rewards = torch.cat([b0[3], b1[3]], dim=0)
        next_critic_obs = torch.cat([b0[5], b1[5]], dim=0)
        dones = torch.cat([b0[6], b1[6]], dim=0)
        return actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones
