# 视觉端到端赛车强化学习（TQC）

在 [Assetto Corsa Gym](https://github.com/dasGringuen/assetto_corsa_gym)（NeurIPS 2024 仿真基准，MIT 许可）之上完成的硕士论文代码：只用车载前视图像与车辆状态，在抓地极限附近完成巴塞罗那赛道的驾驶决策与控制。

```
64×64 前视图像 ─┐
                ├─→ 视觉 backbone ─┐
25 维车辆状态 ──┘                  ├─→ 策略 ─→ 转向 / 油门 / 制动（25 Hz）
                         语言指令 ─┘
```

## 本仓库相对上游的改动

- **几何监督的视觉预训练**：4 层卷积 + `8192 → 512 → 128` 投影头，24 维赛道几何标签（11 条射线、横向间距、12 个前瞻曲率），41,793 对图像；卷积层冻结、投影头微调。
- **非对称 Actor–Critic**：Actor 只用 128 维视觉嵌入 + 25 维车辆状态；Critic 在训练期额外看到 531 维赛道路径点与横向间距（共 552 维），部署时随 Critic 一起移除，策略不依赖全局地图或定位。
- **TQC 分位 critic**：3 个 critic × 25 个分位，目标分布截断最高的 2 个分位，抑制 Q 值高估；与 SAC、DDPG 在同一预算、同一评估协议下对照。
- **评测与计时**：按 `LapDist` 回绕切圈、用 `currentTime` 正向增量计时；分段用时、速度剖面、转向 RMS、横向偏差与完成性（多次尝试）测试。
- **推理部署**：ONNX 导出 + TensorRT FP16，单帧约 10 ms，满足 25 Hz 闭环。
- **VLA 扩展**：Vision + Language + State → Action/Trajectory，行为克隆 / SFT 冷启动 + 指令平衡采样，PPO/GRPO 轨迹级奖励精调；指令跟随率 70% → 85%，未见指令成功率 +10–15 个百分点，精调后环境交互步数减少约 55%。

## 主要结果

| 方法 | 最佳圈速 | 说明 |
|------|---------|------|
| TQC  | 85.03 s | 3 critics × 25 quantiles，截断最高 2 个分位 |
| SAC  | 87.14 s | 2 critics，熵正则 |
| DDPG | 93.77 s | 单 critic，确定性策略 |

TQC 在弯心的最低速度高于 SAC 与 DDPG，速度剖面整体最接近 AI 参考圈；三次尝试共 12 个计时圈零出界。

## 目录

```
train.py                       训练 / 测试入口（--train / --test --load_path）
config.yml                     训练超参数、观测与奖励配置
algorithm/discor/discor/       算法实现：tqc.py、sac.py、ddpg.py、network.py、agent.py
common/                        日志与工具
assetto_corsa_gym/AssettoCorsaEnv/   仿真客户端与 Gym 接口（上游）
data/                          数据集说明与路径配置
train_phase1_encoder*.py       视觉预训练脚本
eval_backbone_suite.py         回归头评估（MSE / RMSE / MAE / R²、逐标签、潜变量统计）
plot_*.py                      论文图表脚本
visual_backbone_build_log.md   视觉 backbone 搭建与消融记录
SAC_to_TQC_实施说明.md          从 SAC 迁移到 TQC 的改动说明
```

## 运行

1. 按 `INSTALL.md` 安装 Assetto Corsa 插件，并按上游说明准备赛道 occupancy grid 与数据集（Hugging Face `dasgringuen/assettoCorsaGym`）。
2. 安装依赖：`pip install -r requirements.txt`（上游环境为 Python 3.9 + PyTorch 1.12.1）。
3. 视觉预训练：`python train_phase1_encoder_24d_logloss.py --data <数据目录> --out phase1_encoder_24d_proj512.pth`
4. 训练：`python train.py`
5. 测试：`python train.py --test --load_path <checkpoint 目录> Agent.num_eval_episodes=3`

注意：脚本里的数据与 checkpoint 路径是作者机器上的绝对路径，运行前请改成自己的路径。仓库不含数据集与权重。

## 许可证与致谢

上游 `assetto_corsa_gym` 为 MIT 许可，见 `LICENSE`。仿真环境、数据集与 Gym 接口来自：

```bibtex
@inproceedings{aremondaNEURIPS2024,
  title     = {A Simulation Benchmark for Autonomous Racing with Large-Scale Human Data},
  author    = {Remonda, Adrian and Hansen, Nicklas and Raji, Ayoub and Musiu, Nicola and Bertogna, Marko and Veas, Eduardo and Wang, Xiaolong},
  booktitle = {Conference on Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}
```
