# 固定观测集上的 Hopper proprio 重建对照

## Checkpoint 与分组

使用本地 `logdir` 下 510k 预算、已保存最终权重且有临近预算末次评估的 Dreamer Hopper proprio 运行。按保存的 Hydra 配置要求 `reconstruction.enabled` 与 `model.physics_decoder.enabled` 同时关闭。对于引入这两个可选功能之前的配置，缺省按关闭处理，同时检查权重中没有 `physics_head.*`。普通 Dreamer 观测 decoder 是本次被测对象。按末次 `episode/eval_score` 分为 <1、[1,50)、≥50 三组。比较单位为训练运行；相同 seed 在不同方法中重复。

## 共享观测

固定 7 个未开启上述功能的策略作为来源，另设一个逐决策独立采样 [-1,1] 均匀动作的来源。策略包括 CC、CQ、VE，覆盖低、中、高末评。每个来源都用环境 reset seeds 31001–31004，执行相同的 4 个初态，每回合 500 次动作决策，action repeat = 2。学习策略使用 actor 分布的 mode，RSSM 仍采样后验。保留原始 position、velocity、touch、is_first、传入动作和决策奖励；proprio 模型不使用图像。采集与评分都运行在 CPU，使用冻结权重。来源及实得回报见 [episodes.csv](episodes.csv)。

## 损失与汇总

从 reset 开始，让每个被测模型用自己的 encoder 和 RSSM 读完相同的动作及真实观测历史。评分对象是每一步的后验观测重建，排除初始 reset 行。三个通道各按仓库训练时的 `-dist.log_prob(observation)` 计算，即在 symlog 空间对该通道各维平方误差求和，随后跨观察步求平均。总损失为三通道之和。position 额外拆成 rootz、rooty 和四个局部关节，用于核查分量。

主要结果每个模型有 16,000 步，32 个完整 episode 等长，因此平均时每种来源和每个 reset 等权。每组对单模型损失取中位数，同时给出四分位区间。另按单步真实决策奖励分层（0、0 到 1 之间、≥1），在每一层按实际步数计权。成对胜率是任取一个高分模型和一个低分模型时，前者总损失更低的模型对占比，平手计半；这些对共享观测和模型，不能当作独立试验。对照包括剔除全部 7 个来源 checkpoint、仅保留显式 `_recoff_` 命名的运行、相同方法和日期内部的高低分 seed 对比。所有筛选均保留同一测试集。

## 复现

从仓库根目录用项目 Python、`PYTHONPATH=.` 执行 [experiment.py](experiment.py) 的 `collect` 和 `score` 阶段，再执行 [compare.py](compare.py)。本次测试输入保存在 [observations.npz](observations.npz)；[checkpoints.csv](checkpoints.csv) 列出每个实际受测运行。对于已写入的 episode 明细，score 支持按完整 checkpoint 续跑；若重新生成不同的输入，应使用新的结果目录。
