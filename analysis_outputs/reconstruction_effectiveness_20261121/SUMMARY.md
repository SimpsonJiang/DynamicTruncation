# 截断重建效果诊断：TensorBoard + 保存配置 + 拒绝记录

日期：2026-11-21。范围：1120 批次 4 种重建设置 × 3 任务 × seeds 1/42/100，共 36 次已完成运行；以及 3 组历史截断设置 × 3 任务 × 3 seeds，共 27 次参考运行。

## 直接结论

已直接读取本地 TensorBoard event 文件，抽取 63 次运行的 744716 条 scalar records，保留 323390 条相关标量点。与 `metrics.jsonl` 的共同指标对照，最大绝对差约 2.98e-8。两者来自同一个 logger；控制台一位小数的输出才明显损失精度。TensorBoard 默认 simple_value 是 float32，不能一概称它比 JSON 更精确。

当前最强证据指向：**想象状态的物理恢复可靠性不足，导致有效重建数据供应有限；被接受的状态是否与 latent 动力学一致仍未被监测。** 同时，这批 decoder 的监督不回传世界模型，只训练从既有表示到物理状态的映射。结果更符合学习到低收益行为/数据分布变化，暂未看到关键标量的数值发散证据。

拒绝率说明候选恢复质量有明显问题，但被拒绝的分支没有直接成为有效 replay；不能把拒绝率当作进入 replay 的坏数据比例，也不能仅凭拒绝率证明全部性能下降的因果来源。

## 1. 效果下降集中在哪里

每格为历史截断参考 → 1120 截断重建，最终 eval 的 3-seed 均值；详细 sample SD 和单 seed 值见 evidence/group_summary。

| 任务 | CC adv-off | CQ adv-off | CQ adv-pos |
|---|---:|---:|---:|
| finger_spin | 933.43 → 789.43 | 788.97 → 690.90 | 607.83 → 602.70 |
| hopper_hop | 110.09 → 113.77 | 114.47 → 14.49 | 120.13 → 63.85 |
| quadruped_run | 186.39 → 159.30 | 298.35 → 175.93 | 489.73 → 166.36 |

因此不能笼统说每组都明显下降。CQ Hopper 的下降最显著：adv-off 均值约 -87.3%，adv-pos 约 -46.8%；CQ Quadruped adv-pos 均值约 -66.0%。这些是描述性变化，不是 3 seeds 的显著性检验结论。

CC adv-pos 的旧完整日志目录当前缺失，不能像其他三组一样核对过程曲线。既有结果表的最终均值为 finger=606.07、hopper=74.10、quadruped=183.46；重建后分别为 619.20、43.93、188.25。这里只保留其历史表口径，不伪造 TensorBoard 参考曲线。

历史组和 1120 不是严格同代码的一键开关消融。CQ 保存的主要预算/AR/train_ratio/H/metric/adv_mode/ensemble_type 一致；CC 旧配置没有新字段 ensemble_type/advantage_mode，需结合旧实现默认值解释。源码版本、采样实现和随机数路径等不能完全由 config.yaml 恢复。部分差距在 100k、尚未实际重建时就已出现：CQ off finger 的参考/重建均值约 574.1/388.6。因此不能把全部差值直接归因于已提交重建数据。

曲线：`evaluation_comparison.png`。蓝色历史参考，橙色 1120，阴影为 seed sample SD，无平滑；100k 虚线为配置的重建 warmup。

## 2. 恢复起点可靠性：当前最强的直接证据

按任务合并四设置、12 次运行：

| 任务 | 恢复尝试 | 恢复时直接拒绝 | 拒绝率 | 全程重建交互占比均值 | 后期 batch 有效重建占比均值 |
|---|---:|---:|---:|---:|---:|
| finger_spin | 3456 | 98 | 2.84% | 6.28% | 5.85% |
| hopper_hop | 3629 | 1323 | 36.46% | 4.35% | 4.07% |
| quadruped_run | 2537 | 1701 | 67.05% | 1.60% | 1.38% |

后期 batch 指 400k–510k 已记录 update batch 的均值，不是训练全过程按样本量加权的精确比例。全程交互计数包含失败/最终丢弃分支，并不等于最终有效 replay 占比。

拒绝详情中，绝大多数拒绝发生在 `phase=restore, branch_step=0`，而非运行很久以后：共 finger 98 次恢复拒绝/7 次 rollout 拒绝，hopper 1323/88，quadruped 1701/35。

Quadruped 恢复穿透拒绝样本的穿透深度中位数约 0.118，P90 约 0.387；深度与对应阈值的比值中位数约 6.52。例子：

`logdir/CQ_wasser_symlog_advpositive_only_f64_H15/dmc_quadruped_run_proprio_s1_1120/reconstruction_rejections.jsonl:3`

```text
phase=restore, branch_step=0
geom_names=[floor, foot_front_right]
depth=0.2585119305, threshold=0.0170871146
```

这不是只差一个浮点末位的拒绝。普通真实轨迹上的 guard 验证误拒率则全部小于配置的 1% 上限：Quadruped 各 run 约 0.096%–0.500%，Hopper 约 0.036%–0.648%。因此“guard 把普通状态普遍拒绝了”不符合当前记录；不应优先放宽物理检查来增加样本量。

不过，即使 finger 的起点通过率高，也不能据此证明恢复正确：穿模检查只检测一类物理不可行性，并不验证速度、任务状态、接触、奖励以及 latent 的一跳/多跳一致性。

## 3. Decoder 训练域和调用域存在关键差别

当前数据链路对应保存配置的 detached 模式：

```text
监督训练：posterior feature（由真实/已续跑观测更新）→ decoder → 对照 physics/core
实际恢复：imagined feature（想象多步后的截断边界）→ decoder → MuJoCo
```

位置：`dreamer.py:612` 的 detached physics training；`dreamer.py:805` 的候选构建；`reconstruction/controller.py:208` 的 decode/恢复请求。候选来自截断边界，而且要求模型 full_adv 为正。正预测优势并不保证真实模拟器收益高；在不确定状态上按预测优势挑选可能放大模型乐观偏差，但目前没有记录候选预测与实际分支收益的对应校准误差，尚不能量化该偏差。

36 份保存配置都为 `model.physics_decoder.grad_to_wm=false`。这意味着 physics loss 没有直接训练 RSSM/encoder 去保留重建所需信息；但这些网络仍通过普通/重建数据上的 Dreamer loss 学习。当前 uv_run.sh 的 true 设置属于未来/新启动配置，不能追溯解释旧批次。

TensorBoard 有 `train/loss/physics`，但没有 held-out 物理 RMSE、posterior/imagined 分开误差、恢复后一步一致性、接触/奖励一致性等 scalar tags。因此目前无法用“小训练 loss”证明想象状态已能准确重建。三任务 loss 使用各自在线归一化和不同坐标分组，不能把跨任务 loss 比值解释成相同单位的状态误差比值。Quadruped 本任务前期/后期 normalized physics train loss 均值约 0.0667/0.1167，至少也不支持其在后期已经普遍收敛到极小误差。

## 4. 训练指标更符合低回报数据/策略问题，而非已观测到的数值爆炸

检查的关键 scalar points 中没有 NaN/Inf。没有观察到全面 loss 发散的证据；这不排除未记录的梯度问题或个别跳过的 AMP step。

CQ adv-off Hopper 后期（400k–510k）对比：

| 指标 | 历史截断参考 | 截断重建 |
|---|---:|---:|
| reward loss | 0.05514 | 0.00154 |
| imagined reward mean (`train/rew`) | 0.08698 | 0.00246 |
| imagined value mean (`train/val`) | 66.14 | 2.40 |
| 最终 eval | 114.47 | 14.49 |

reward loss 很小的同时预测奖励和实际 eval 都很低，更符合反复观察/预测低奖励数据，并不能说明 reward model 更有用。这里 train/rew 是想象奖励预测，train/val 是折扣 value，均不能直接与 500-step episode score 等同。

Quadruped 后期行为也发生变化：CC off 的 action entropy 均值约 12.66 → -1.19，CQ pos 约 5.98 → -0.91。连续分布的微分熵可以为负；证据是相对显著下降，提示策略分布收紧，配合低 eval 更像低收益行为的收敛。没有视频/动作逐维统计，不能直接断言它一定在原地站立。

重建还与截断统计共同变化：CQ off Quadruped 的后期有效想象长度约 13.07 → 11.67，CQ pos 约 13.33 → 12.12。Replay 变化会影响世界模型、critic、uncertainty 和后续 imagined loss；`ret[:,0]` 进入 repval targets，因此影响不限于重建行本身。现有日志不足以将这个反馈确定为最初原因。

## 5. 其他需验证机制

- 分支根使用想象时的保存 latent，物理环境使用 decoder 恢复后的状态；即使不穿模，二者仍可能不一致。这需要功能一致性检查，而非只看接受率。
- Root latent 按设计禁止普通 replay latent 回写覆盖。长期保留的 root seed 是否因模型更新变得陈旧，需要测量；目前没有该误差指标，不能定性为实现 bug。
- 候选以正 full_adv 排序，且大量过期，可能未覆盖真正有学习价值/可恢复的边界；没有候选级收益校准数据来证明。
- CC/CQ 训练目标和成员数不同，不能拿两类方法之间的差异当成纯重建效果。

## 建议的验证顺序

1. **优先检查恢复功能准确性**：同一 checkpoint 上分开验证 posterior/imagined feature 的物理误差，以及相同动作下的一步/短期观测、奖励、接触和状态续跑一致性。先判定通过 guard 的状态是否真的对应保存 latent。
2. **做 oracle 对照定位 decoder 影响**：使用同动作序列真实推进获得的对应物理状态替换 decoder 预测，与原 decoder 分支和不重建对照。保持候选选择、预算和训练设置一致。该验证尚未执行；需明确数据和预算。
3. **统一代码版本的重建开关对照**：保留 physics head 训练但关闭 replay 分支（decoder_only），再比较 reconstruction on，以隔离 decoder/随机数/事务采样路径与真实分支数据影响。
4. 当前的 grad_to_wm=true 能增加物理监督到表示的梯度，但不自动解决 imagined-state 分布偏移；应与功能误差和分支接受质量一起评估。
5. 保留 guard。Decoder 训练域/泛化未确认前，不应仅为凑满 ratio=10% 而放宽碰撞条件或提高注入比例。

本次未选择 checkpoint 启动新 GPU 评估/训练，没有修改生产代码或当前启动配置。上述因果验证属于后续实验，不应把建议写成已验证结论。

## 证据文件

- `evidence.json`：每次运行的 config、最终 summary、guard、标量阶段统计、TensorBoard 来源及校验差。
- `selected_tensorboard_series.json` / `selected_scalars.csv`：所选标量的完整 step/value/wall_time，可复核精度与曲线。
- `group_summary.csv`：组均值、SD、eval AUC、恢复拒绝率、实际重建比例和后期统计。
- `findings.json`：穿透深度/阈值分布、拒绝示例、100k 前后 eval、保存配置比较。
- `evaluation_comparison.png`：无平滑均值 ± sample SD 的历史参考与 1120 曲线。
- `analyze.py` / `inspect_findings.py` / `plot_diagnostics.py`：本次只读分析脚本。
