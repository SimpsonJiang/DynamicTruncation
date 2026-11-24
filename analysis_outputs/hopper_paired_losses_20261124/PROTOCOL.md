# Hopper 观测与奖励损失联合复测

同一次冻结前向计算产生每一步的观测和奖励预测。原始输入为上次实验保存的 [observations.npz](../hopper_recoff_diverse_20261124/observations.npz)、[checkpoint 清单](../hopper_recoff_diverse_20261124/checkpoints.csv) 与 [episode 清单](../hopper_recoff_diverse_20261124/episodes.csv)，打分前核验三者 SHA-256。评分程序只从以上文件与原始 checkpoint 取数。[联合前向代码](score.py)

- 70 个 Hopper proprio 最终 checkpoint，均关闭 reconstruction 及辅助 physics decoder。按上次末评分组：近零 <1（12 个），中间 [1,50)（20 个），高分 ≥50（38 个）。
- 7 个冻结策略和 1 个随机动作策略，环境种子 31001–31004，32 条完整 episode 各 500 个动作决策。完整的真实 position、velocity、touch、传入动作、奖励和 reset 标志沿用原始文件。action repeat 为 2。
- 全部在 CPU 上从 reset 计算后验，RSSM 每个 checkpoint 采用原随机种子 56789、原 episode 排列和同样的 batch / chunk 形状。第 0 行仅作为 reset 上下文。对第 1–500 行，decoder 和 reward head 都用同一对后验 stoch/deter，分别对齐该行真实观察和两次环境步奖励之和。
- 观测损失是三项 symlog 平方误差之和，reward loss 是 255 桶 TwoHot 交叉熵（nats）。同时保存标签熵与标量奖励 MAE。交叉熵逐步用独立的相邻桶插值和 log-softmax 复核。
- 分区沿用全部、奖励恰为 0、0 < 奖励 < 1、奖励 ≥1。两个头使用同一布尔掩码。先按 checkpoint、来源、episode 和奖励区间计算；总体每个 checkpoint 有同样的 16,000 步，各运行在分组中等权。按组比较中位数及四分位数。
- 重复仅显式 recoff、排除产生测试轨迹的 7 个 checkpoint、同方法/日期对比、按三种奖励区间等权和删除单个来源/初态的敏感性检查。两类 loss 的绝对值量纲不同，比较组间差别、相对下降和排序。模型对胜率仅为本组样本的描述。

## 复现与核验

在仓库根目录设置 `PYTHONPATH=.`，用项目 Python 分别运行 `score.py --part 0`、`--part 1`、`--part 2`（脚本路径见上文），再运行 [report.py](report.py)。`steps/00.npz` 至 `steps/69.npz` 按原清单顺序保存每步重新计算的结果（时间 × episode）；文件内的 run 字段确认 checkpoint 身份。脚本支持跳过本输出目录内已经完整写出的同一批次结果。

独立核验使用完整 Dreamer，对两个 checkpoint（CC off seed 1、CC positive_only seed 42）的全部 32 条 episode 的前 64 步，从头调用 encoder、RSSM observe、decoder 与 reward head 并与联合输出比较。[逐通道最大绝对差](direct_forward_check.json) 最终重建值的历史对账在联合统计全部生成后执行，[校验文件](validation.json) 记录行数、输入哈希和各项绝对差最大值。
