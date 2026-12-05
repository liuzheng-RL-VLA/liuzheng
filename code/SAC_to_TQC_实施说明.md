# 从 SAC 换成 TQC —— 完整实施方案

> 目标：把 `E:\ours4(tqc)` 里当前运行的 **SAC** 算法换成 **TQC（Truncated Quantile Critics）**。
> 现状：**TQC 代码已经写好并接好了**（`tqc.py` 完整、`train.py` 有分支、`__init__.py` 已导入、`config.yml` 有参数段）。
> 所以本方案的核心是：**核对现有 TQC 是否正确，确认契约没被破坏，然后跑 `--algo tqc` 验证。**

---

## 一、TQC 相对 SAC 改了什么（原理，务必先理解）

| | SAC | TQC |
|---|---|---|
| Critic 输出 | 每个 Q 网络输出 1 个标量 | 每个 Critic 输出 **一组分位数（num_quantiles=25）**，是一个分布 |
| Critic 数量 | 2 个（Twin Q） | **num_critics=3 个**（ensemble） |
| 目标值 | `min(Q1,Q2) + α·entropy` | 把所有 critic 的分位数 **拼起来→排序→砍掉最高的 top_quantiles_to_drop=2 个→取平均** |
| Critic loss | MSE | **分位数 Huber loss（非对称）** |
| 消除过估计 | min 取双 Q | **截断最高分位数**（更激进去偏） |

**截断（truncation）是 TQC 的精华**：Q 网络容易高估价值，TQC 直接把分布里最高的 2 个分位数扔掉，用剩下的 73 个（3 critics × 25 − 2）的平均值当目标，比 SAC 的 min 更彻底地压过估计。

**Actor 完全不变**：TQC 的 Actor 和 SAC 用**同一个** `GaussianPolicy`（含视觉 encoder + proprio），所以视觉编码器冻结策略、Actor 输入维度、非对称结构全部原样保留。

---

## 二、涉及的 4 个文件（现状 / 要做什么）

### 1. `algorithm\discor\discor\algorithm\tqc.py` —— 已写好，核对即可

这是核心。它定义了：
- `QuantileQFunction`：单条 critic，输入 `[state_dim+action_dim]`，输出 `[batch, num_quantiles]`
- `QuantileEnsemble`：`ModuleList` 包 `num_critics` 条 `QuantileQFunction`
- `class TQC(Algorithm)`：非对称 + 视觉版 TQC

**必须满足的接口契约（和 sac.py 完全一致）：**
```python
TQC.__init__(actor_dim, critic_dim, action_dim, device, gamma, nstep,
             policy_lr, q_lr, entropy_lr, policy_hidden_units, q_hidden_units,
             target_update_coef, log_interval, seed,
             use_image, image_feature_dim, visual_encoder_type,
             num_quantiles, top_quantiles_to_drop, num_critics)
```
- Actor 用 `GaussianPolicy(proprio_dim=actor_dim, use_image=..., visual_encoder_type=...)` —— 和 SAC 同款
- Critic 用 `QuantileEnsemble(num_critics, critic_dim, action_dim, num_quantiles, q_hidden_units)` —— **注意 state_dim 必须是 critic_dim（552），不是 actor_dim**

### 2. `train.py` —— 已写好 `--algo tqc` 分支，核对即可

第 150-162 行，关键点：**用 critic_dim 喂 Critic**，和 SAC 分支一样：
```python
elif args.algo == 'tqc':
    actor_dim = obs_space["actor"]["proprio"].shape[0]
    critic_dim = obs_space["critic"].shape[0]
    algo = TQC(actor_dim=actor_dim, critic_dim=critic_dim, action_dim=action_dim,
               device=device, seed=config.seed,
               use_image=use_image, visual_encoder_type=encoder_type,
               **OmegaConf.to_container(config.TQC))
```

### 3. `algorithm\discor\discor\algorithm\__init__.py` —— 已导入

第 7 行 `from .tqc import TQC`，无需改动。

### 4. `config.yml` —— 已有 TQC 段（第 85-97 行），核对即可

```yaml
TQC:
  gamma: 0.99
  nstep: 3
  policy_lr: 0.0003
  q_lr: 0.0003
  entropy_lr: 0.0003
  policy_hidden_units: [256, 256, 256]
  q_hidden_units: [256, 256, 256]
  target_update_coef: 0.005
  log_interval: 10
  num_quantiles: 25
  top_quantiles_to_drop: 2
  num_critics: 3
```

**⚠️ 注意 `num_critics: 3` 是刻意定的**（不是论文默认 5）：5 个 critic 的 `[256,256,256]` 网络每步更新约 44ms，会超 25Hz 控制周期（40ms），降到 3 个后约 30ms。**不要擅自改回 5。**

---

## 三、绝对不能破坏的契约（红线）

TQC 是在**非对称 + 视觉 + policy_delay** 框架上替换 Critic，以下必须原样保留：

1. **batch 是 7 元组**（不是老的 5 元组）：
   ```python
   actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones = batch
   ```
   来源在 `replay_buffer.py` 的 `_sample_batch` 返回 `(actor_obs, critic_obs, actions, rewards, next_actor_obs, next_critic_obs, dones)`。
   **老版 `tqc_doubleQ.py` 用的是 5 元组 `(states, actions, rewards, next_states, dones)`，是非对称+非视觉的旧实现，别用它，别被它带偏。**

2. **actor_obs 是 dict**：`{"image": (B,3,64,64), "proprio": (B,25)}`；**critic_obs 是纯 tensor**（B,552）。TQC 的 `calc_policy_loss` 和 `_calc_target` 里取 `next_actor_obs["proprio"]` / `next_actor_obs["image"]`，同时用 `next_critic_obs` 喂 Critic —— 这是非对称的关键。

3. **policy_delay 机制**：`agent.py` 里 `update_online_networks(batch, writer, update_policy=...)`，Q 每步更新、Actor 每 3 步更新。TQC 的 `update_online_networks` 必须保留 `update_policy` 形参，否则会报 TypeError。

4. **Actor 永远看不到特权信息**：image + proprio(25) 不含 gap / sensors / course_points。Critic 才看 552 维。

5. **不要动 SAC 核心数学、不要动 conda/包**（red lines）。

---

## 四、TQC 核心代码（供核对，若现有 tqc.py 有 bug 就按这个改）

### QuantileQFunction（单条 critic，输出分位数）
```python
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
        return self.net(torch.cat([state, action], dim=-1))   # [B, num_quantiles]
```

### QuantileEnsemble（N 条 critic 的集合）
```python
class QuantileEnsemble(nn.Module):
    def __init__(self, num_critics, state_dim, action_dim, num_quantiles=25, hidden_units=[256, 256, 256]):
        super().__init__()
        self.critics = nn.ModuleList([
            QuantileQFunction(state_dim, action_dim, num_quantiles, hidden_units)
            for _ in range(num_critics)])
    def forward(self, state, action):
        return [c(state, action) for c in self.critics]
```

### 目标值（截断最高分位数）
```python
def _calc_target(self, rewards, next_actor_obs, next_critic_obs, dones):
    with torch.no_grad():
        next_actions, next_entropies, _ = self._policy_net(
            next_actor_obs["proprio"], next_actor_obs["image"])
        tq_list = self._target_q_net(next_critic_obs, next_actions)      # N 个 [B, 25]
        all_tq = torch.cat(tq_list, dim=1)                               # [B, N*25]
        sorted_tq, _ = torch.sort(all_tq, dim=1)
        truncated_tq = sorted_tq[:, :-self._top_quantiles_to_drop]       # 砍掉最高 2 个
        next_q = truncated_tq.mean(dim=1, keepdim=True) + self._alpha * next_entropies
    return rewards + (1.0 - dones) * self._discount * next_q
```

### Critic 损失（分位数 Huber）
```python
def _calc_q_loss(self, q_list, target):
    N = q_list[0].size(1)                       # num_quantiles
    target = target.expand(-1, N).detach()
    tau = torch.linspace(0.5 / N, 1 - 0.5 / N, N, device=target.device).view(1, -1)
    def quantile_huber(pred, tgt):
        td = tgt - pred
        huber = F.smooth_l1_loss(pred, tgt, reduction='none')
        weight = torch.abs(tau - (td < 0).float())      # 分位数非对称权重
        return (weight * huber).sum(dim=1).mean()
    return sum(quantile_huber(q, target) for q in q_list) / len(q_list)
```

### 策略损失（同样截断，最大化截断后的均值 Q）
```python
def calc_policy_loss(self, actor_obs, critic_obs):
    sampled_actions, entropies, _ = self._policy_net(actor_obs["proprio"], actor_obs["image"])
    q_list = self._online_q_net(critic_obs, sampled_actions)   # N 个 [B, 25]
    all_q = torch.cat(q_list, dim=1)
    sorted_q, _ = torch.sort(all_q, dim=1)
    truncated_q = sorted_q[:, :-self._top_quantiles_to_drop]
    q = truncated_q.mean(dim=1, keepdim=True)
    policy_loss = torch.mean(-q - self._alpha * entropies)
    return policy_loss, entropies
```

### 保存/加载（分位数网络用 state_dict）
```python
def save_models(self, save_dir):
    super().save_models(save_dir)
    self._policy_net.save(os.path.join(save_dir, 'policy_net.pth'))
    torch.save(self._online_q_net.state_dict(), os.path.join(save_dir, 'online_q_net.pth'))
    torch.save(self._target_q_net.state_dict(), os.path.join(save_dir, 'target_q_net.pth'))

def load_models(self, load_dir):
    self._policy_net.load(os.path.join(load_dir, 'policy_net.pth'))
    self._online_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'online_q_net.pth')))
    self._target_q_net.load_state_dict(torch.load(os.path.join(load_dir, 'target_q_net.pth')))
```

---

## 五、运行 / 验证步骤

```powershell
cd E:\ours4(tqc)
python train.py --algo tqc
```

（默认 `--algo sac`，所以之前一直跑的是 SAC；换成 `tqc` 即切换。）

启动后依次核对日志：
1. `Configuration:` 打印出 `TQC` 段，确认 `num_quantiles: 25 / top_quantiles_to_drop: 2 / num_critics: 3`
2. 没有 `TypeError: update_online_networks() got an unexpected keyword argument 'update_policy'`（说明 7 元组 + policy_delay 契约 OK）
3. tensorboard 里出现 `loss/Q`、`stats/alpha`、`stats/entropy` 且数值不 NaN
4. `step_perf_mean` < 0.040（确认 25Hz 没被 3 critic 拖慢）

---

## 六、已知坑（务必注意）

1. **别用 `tqc_doubleQ.py`**：那是老的非对称、非视觉、5 元组 batch 的 TQC（`TwinnedQuantileCritic` 只有 2 个 critic、没有视觉 encoder）。它和现在的 7 元组非对称框架不兼容。正确的是 `tqc.py`。
2. **`num_critics` 别改成 5**：会超 40ms 控制周期。保持 3。
3. **pycache 陈旧**：如果改了代码不生效，先删 `algorithm\discor\discor\**\__pycache__`。
4. **`visual_encoder_type: phase1_pretrained`** 会从硬编码路径 `E:/ours/phase1_encoder.pth` 加载预训练 encoder（`network.py` 内），跑之前确认该文件存在，否则 Actor 初始化报错（SAC 也是这个依赖，非 TQC 独有）。
5. **gamma/nstep 不一致是正常的**：TQC 段 `gamma: 0.99`，SAC 段是 `0.992`，这是各自算法的超参，不是复制错误。

---

## 七、一句话总结给执行 AI

> 别重新造轮子：`tqc.py` 已经是正确的非对称+视觉 TQC。你只需核对它满足第二节的接口契约、别去碰 `tqc_doubleQ.py`、保持 `num_critics=3`，然后 `python train.py --algo tqc` 跑起来看 loss 和 25Hz 是否正常即可。
