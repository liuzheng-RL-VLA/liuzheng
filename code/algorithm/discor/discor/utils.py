from collections import deque
import numpy as np
import torch
from torch import nn
import math
import torch.nn.functional as F

def update_params(optim, loss, retain_graph=False):
    optim.zero_grad()
    loss.backward(retain_graph=retain_graph)
    optim.step()


def disable_gradients(network):
    for param in network.parameters():
        param.requires_grad = False


def _soft_update(target, source, tau):
    target.data.copy_(target.data * (1.0 - tau) + source.data * tau)


def soft_update(target, source, tau):
    assert isinstance(target, nn.Module) or isinstance(target, torch.Tensor)

    if isinstance(target, nn.Module):
        for t, s in zip(target.parameters(), source.parameters()):
            _soft_update(t, s, tau)

    elif isinstance(target, torch.Tensor):
        _soft_update(target, source, tau)

    else:
        raise NotImplementedError


def assert_action(action):
    assert isinstance(action, np.ndarray)
    assert not np.isnan(np.sum(action)), 'Action has a Nan value.'


class RunningMeanStats:

    def __init__(self, n=10):
        assert isinstance(n, int) and n > 0
        self._stats = deque(maxlen=n)

    def append(self, x):
        self._stats.append(x)

    def get(self):
        return np.mean(self._stats)

def project_distribution(next_atoms, next_probs, atoms):
    """
    Project a batch of target atom values & probabilities
    onto fixed support `atoms` using C51 projection.
    next_atoms: (batch, 1, num_atoms)
    next_probs: (batch, 1, num_atoms)
    atoms:      (num_atoms,) torch tensor
    returns:    (batch, 1, num_atoms)
    """
    batch_size, _, num_atoms = next_probs.shape

    # 提前把 v_min, v_max, delta_z 都转成 Python float
    v_min = float(atoms[0].cpu().item())
    v_max = float(atoms[-1].cpu().item())
    delta_z = float((atoms[1] - atoms[0]).cpu().item())

    # 输出张量和 next_probs 同设备同形状
    projected = torch.zeros_like(next_probs)

    for b in range(batch_size):
        for j in range(num_atoms):
            # 取概率和原子值，并转换为 float
            p = next_probs[b, 0, j].item()
            z = next_atoms[b, 0, j].item()

            # clamp 到 [v_min, v_max]
            z = min(v_max, max(v_min, z))

            # 计算投影位置 bj
            bj = (z - v_min) / delta_z
            l = int(math.floor(bj))
            u = int(math.ceil(bj))
            m = bj - l

            if l == u:
                projected[b, 0, l] += p
            else:
                if 0 <= l < num_atoms:
                    projected[b, 0, l] += p * (u - bj)
                if 0 <= u < num_atoms:
                    projected[b, 0, u] += p * (bj - l)

    return projected


def huber_loss(predictions, targets, delta=1.0):
    """Elementwise Huber (smooth L1) loss, returns same shape as inputs."""
    return F.smooth_l1_loss(predictions, targets, reduction='none')
