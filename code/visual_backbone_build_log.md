# 视觉 Backbone 搭建与接入 RL 完整记录（tqc2）

> 用途：论文写作素材 + 后续 Claude 会话快速回顾。
> 记录从 **Phase-1 监督预训练 → 投影头降维 → 冻结/开放权重 → 接入 RL** 的完整决策链，含所有关键数字、文件与行号。

---

## 1. 背景与目标

本项目是非对称 Actor-Critic（CTDE）架构：

- **Actor**（执行侧）：只能看到 **图像 3×64×64 + proprio（25 维）**，不允许接触任何全局特权信息（红线 #6）。
- **Critic**（训练侧）：看到 **552 维特权信息**（赛道几何、全局状态等），训练时辅助、执行时丢弃。

直接从 RL 端到端学 64×64 图像特征是出了名的慢且不稳（高维像素 → 稀疏奖励）。因此采用两阶段：

1. **Phase-1 监督预训练**：用 AC 采集的离线数据，让 CNN 学会从图像回归「赛道几何 / 车辆状态」标签，得到一个好的**视觉特征提取器**。
2. **Phase-2 RL**：把这个预训练 encoder 装进 Actor，冻结卷积层、只开放投影头，让它在 RL 数据上小幅自适应。

> 论文核心判断（用户反复强调）：Phase-1 的 val loss 从 0.1217 调到 0.1201 这种千分位微调**不重要**；重要的是**这个视觉 backbone 最终有没有让 TQC 的 best lap 继续下降**。

---

## 2. Phase-1 监督预训练

### 2.1 任务定义

- **输入**：`(B, 3, 64, 64)` 图像，float，值域 [0,1]（BGR 顺序，来自 screen capture）。
- **输出**：24 维连续标签的回归。
- **数据**：41,793 对 `(image, label)`，90% 训练 / 10% 验证。
- **损失**：MSE，标签先做 z-score 归一化（减均值除标准差）。

### 2.2 标签处理：26 维 → 24 维

原始标签 26 维，列顺序为：

```
[sensor_0..10 (11), gap (1), out_of_track (1), LAC_0..11 (12), rl_point (1)]
```

丢弃 2 维（`DROP_DIMS = [12, 25]`）：

| 下标 | 名称 | 丢弃原因 |
|---|---|---|
| 12 | `out_of_track` | 二值接触标志（98.9% 为 0），回归只会学「预测均值」；参考 Imamura 2021，接触标志应由 Phase-2 直接从模拟器读，而非当作图像回归目标 |
| 25 | `rl_point` | 离散赛道线索引（0–2986），本质是分类目标；回归只能恢复粗粒度「哪个弯道」，无法恢复精确点 |

**保留 24 维**：11 个传感器 + gap + 12 个 LAC。

### 2.3 模型架构（Phase-1 的 `Enc` 类）

```
图像 (3,64,64)
 → Conv(3→64, k4 s2 p1) + ReLU
 → Conv(64→128, k4 s2 p1) + ReLU
 → Conv(128→256, k4 s2 p1) + ReLU
 → Conv(256→512, k4 s2 p1) + ReLU
 → Flatten  → 512×4×4 = 8192 维
 → 投影头 (见 §3) → 128 维 embedding
 → Linear(128 → 24) 回归头
```

### 2.4 训练配置

| 超参数 | 值 |
|---|---|
| 优化器 | Adam |
| learning rate | 3e-4 |
| batch size | 256 |
| weight decay | 1e-5 |
| epochs | 100 |
| 损失 | MSE（标签 z-score 归一化） |

---

## 3. 降维投影头设计

### 3.1 为什么要投影头

Flatten 之后是 8192 维高维特征。最朴素的做法是单层 `Linear(8192 → 128)`（`proj_hidden=()`）。投影头则是多层的：

```
8192 → *proj_hidden → 128
```

多层 FC 给特征**非线性重组**的空间，让 128 维 embedding 表达能力更强。

### 3.2 关键设计：末层无 ReLU

投影头中间隐藏层都接 ReLU，但**最终 128 维 embedding 不加 ReLU**。原因：保留特征的正负响应（符号信息），避免出现 dead/constant 的死亡神经元。

### 3.3 候选投影头与最终选择

| `proj_hidden` | 结构 | 结论 |
|---|---|---|
| `()` | 8192→128（单层 baseline） | 基线 |
| `(128,)` | 8192→128→128 | 单层加宽 |
| `(512,)` | 8192→512→128 | ✅ **最终选择** |
| `(1024,256)` | 8192→1024→256→128 | 更大，未更优 |

proj512 的 encoder 参数规模：**7,017,024**（含回归头则为 7,020,120）。

---

## 4. 超参数选择过程

### 4.1 快速筛选（25 epochs，只扫 lr / batch，wd 固定 1e-5）

用户明确要求：**不跑 6 组×100 epochs**，只做 25 epochs 快速筛选，看趋势即可。结果：

| 配置 | lr | batch | best val loss | macro R² |
|---|---|---|---|---|
| **A（胜出）** | 3e-4 | 256 | **0.1271** | **0.8201** |
| B | 1e-4 | 256 | 0.1415 | 0.8185 |
| C | 3e-4 | 128 | 0.1386 | 0.7727 |

**结论**：A（lr=3e-4 / batch=256 / wd=1e-5）明显最好，锁定。B 的 R² 接近但 val 差；C 的 batch 128 明显更差（R² 掉到 0.77，train-val gap 大）。

### 4.2 完整 100 epochs 训练

用 A 的超参跑满 100 epochs，得到最终 checkpoint：

- **最终 val loss：0.1217**（这就是最初 proj512 的原始结果，A 的超参恰好与它一致，说明原配置已经是局部最优，不需要再调）

### 4.3 latent 健康检查（筛选运行数据，最终版同模式）

| 指标 | 值 |
|---|---|
| 128 维 dead/constant units | **0 / 128** |
| near-zero ratio | 0.0000 |
| mean per-dim std | ~0.64 |

说明：没有死亡神经元，各维方差健康，128 维 latent 是「活的」。

---

## 5. 接入 RL：冻结 conv / 开放投影头

### 5.1 接入代码（`network.py` 的 `phase1_pretrained` 分支）

```python
self.visual_encoder = VisualEncoder(
    in_channels=3, feature_dim=128, proj_hidden=(512,))   # 必须与 Phase-1 --proj 512 一致
ckpt = torch.load("E:/ours4(tqc2)/phase1_encoder_24d_proj512.pth", map_location="cpu")
state = {f"encoder.{k}": v for k, v in ckpt["encoder_state"].items()}
self.visual_encoder.load_state_dict(state, strict=True)   # strict：任何 key 不匹配即报错
# 冻结 conv（encoder.0/2/4/6），开放 FC 投影头（encoder.9/11）
for name, p in self.visual_encoder.named_parameters():
    is_conv = any(name.startswith(f"encoder.{i}.") for i in (0, 2, 4, 6))
    p.requires_grad = not is_conv
```

### 5.2 为什么「冻结 conv、开放投影头」

- **Phase-1 数据分布**：大多是车在赛道中心、姿态正常的图像。
- **RL 数据分布**：大量 off-center 状态（出界、切弯、救车）。
- 若在 RL 里全放开，小批量 RL 梯度会**冲垮**预训练好的低层卷积滤波器（灾难性遗忘）。
- 因此：**冻结低层视觉特征（conv），只让投影头（FC）在 RL 数据上自适应分布偏移**。

### 5.3 参数规模拆分（live 验证）

| 层 | 形状 | 状态 | 参数量 |
|---|---|---|---|
| encoder.0 / 2 / 4 / 6（4 层 conv） | 3→64→128→256→512 | ❄️ 冻结 | 2,756,544 |
| encoder.9（FC 8192→512）+ encoder.11（FC 512→128） | — | 🔥 开放 | 4,260,480 |
| **合计** | | | **7,017,024** |

`tqc.py` 中 policy optimizer 用 `filter(lambda p: p.requires_grad, ...)`，只把可训练参数交给 Adam，冻结部分不产生梯度。

### 5.4 与 proprio 的融合

图像特征 128 维 + proprio 25 维 → **拼接后先过 LayerNorm**，再进 policy MLP（256×3）。

原因：proprio（速度/位置等，数值较大）会淹没视觉特征（ImageNet 归一化后 ~N(0,0.5)），LayerNorm 做尺度对齐，让两路信息平衡。

---

## 6. 关键文件与行号索引

| 文件 | 关键内容 |
|---|---|
| `train_phase1_encoder_24d.py` | Phase-1 训练脚本：`DROP_DIMS=[12,25]`、`Enc` 类、`--proj` 投影头参数 |
| `algorithm/discor/discor/network.py:55-74` | `VisualEncoder` 类（`proj_hidden` 支持、末层无 ReLU） |
| `algorithm/discor/discor/network.py:287-302` | `phase1_pretrained` 分支：加载 proj512 + 冻结 conv |
| `algorithm/discor/discor/network.py:319-327` | policy 前向：image→encoder→128，与 proprio 拼接 + LayerNorm |
| `algorithm/discor/discor/algorithm/tqc.py:57-61` | TQC 构造 actor，传 `visual_encoder_type` |
| `algorithm/discor/discor/algorithm/tqc.py:72-73` | policy optimizer 只收 `requires_grad=True` |
| `train.py:82-83` | 读 `screen_capture_enable` / `visual_encoder_type` |
| `config.yml:130` | `visual_encoder_type: phase1_pretrained` |
| `config.yml:137` | `screen_capture_enable: True` |

Checkpoint 文件（E:\ours4(tqc2)\）：

| 文件 | 说明 |
|---|---|
| `phase1_encoder_24d_proj512.pth` | ✅ 最终采用（8192→512→128，val 0.1217） |
| `phase1_encoder_24d_proj128.pth` | 单层对照 |
| `phase1_encoder_24d_proj1024_256.pth` | 更大投影头对照 |
| `phase1_encoder_24d_linear.pth` / `phase1_encoder_24d.pth` | 其他对照/旧版 |
| `phase1_encoder.pth` / `phase1_encoder2.pth` | 旧 26 维版本（SAC 时期） |

---

## 7. 复现清单

Phase-1 训练（proj512，100 epochs）：

```powershell
cd E:\ours4(tqc2)
D:\Anaconda\envs\p309\python.exe train_phase1_encoder_24d.py --proj 512 --lr 3e-4 --batch 256 --wd 1e-5 --epochs 100 --out phase1_encoder_24d_proj512.pth
```

接入 RL（`config.yml` 已配好，无需改动）：

```powershell
cd E:\ours4(tqc2); D:\Anaconda\envs\p309\python.exe train.py --algo tqc
```

---

## 8. 论文写作要点与叙事线索

写论文时，backbone 部分建议按这条叙事线走：

1. **动机**：非对称 Actor-Critic 下，Actor 从高维像素学特征又慢又不稳 → 需要视觉预训练。
2. **Phase-1 预训练**：用 AC 离线数据做「图像 → 24 维赛道几何/状态」监督回归，得到特征提取器；说明丢弃 out_of_track / rl_point 的合理性（二值/离散目标不适合回归）。
3. **降维投影头**：8192 → 512 → 128 的非线性投影，末层无 ReLU 保留符号；对比单层 baseline，说明多层投影提升 R²。
4. **迁移策略**：冻结卷积层、开放投影头，理由是 Phase-1 与 RL 的数据分布偏移（centered vs off-center），避免灾难性遗忘。
5. **结果落点**：衡量标准是 **TQC best lap 是否下降**，而非 Phase-1 val loss 的千分位差异。

关键可引用数字：41,793 对数据；26→24 维标签；8192→512→128；encoder 7,017,024 参数（冻结 2,756,544 / 开放 4,260,480）；Phase-1 val loss 0.1217；macro R² 0.82；latent 无死亡神经元。
