# 九个冻结 checkpoint 的 Adv 入库诊断

## 问题与主读数

比较同一个恢复状态上，执行候选首动作 A 与从同一冻结 actor 重新采样首动作 B 的收益。两臂之后都从各自的真实观测闭环行动。主要读数为 16 个真实策略步的累计奖励差 A−B，4、8 步为次要窗口。候选由同一条 Wasserstein 动态截断规则产生，实验检验在这些边界上用 Adv 给动作排序的效果。

## 入选与资源

- 固定使用 CC、proprio、H=15、wasser/symlog、Adv 门控关闭、物理重建开启的 1120 最终模型。在 Finger Spin、Hopper Hop 和 Quadruped Run 上各取 seed 1、42、100。按任务和 seed 选定，不依据得分或恢复率筛模型。
- 所有九个模型均在 GPU 重新运行，包括已有 CPU 结果的 Finger Spin seed 1。严格加载 state_dict 与物理 schema，冻结所有参数、normalizer 和截断阈值，使用 FP32 模型推理、FP64 物理解码，无训练更新。只使用物理 GPU 6、7，每卡一个 worker、一个 CPU 核及单线程 BLAS，分配器上限为每卡总显存的 5%。
- 每个 checkpoint 单独用冻结随机策略及当前 guard 进行 50,000 环境步标定和 50,000 环境步验证。25 个普通环境槽从环境 seed 61010 开始，Torch seed 61001。action repeat=2，误拒门槛沿用 1%。永久验证失败的 checkpoint 记录为未放行，不降低阈值或替换 seed。

## 候选与配对

- 普通来源 episode 从 seed 71000 起，每四个策略步采一个 posterior 起点，保留至少 H+16 步的来源剩余时间。从每个起点采一次完整想象。GPU 乱序 minibatch 至多 128 个起点，五头计算 symlog Wasserstein，每批随机取两头均值计算分支边界完整 λ-return 减 baseline 的原始 Adv。按 checkpoint 冻结阈值、最短前缀 8、bypass 0，收集所有实际截断的普通起点。采样时尚未进行正 Adv 过滤、近重复合并或 Top-K 筛选。
- 分组为 Adv ≤ 0、0 < Adv < 正分的 P90、Adv ≥ 正分的 P90。每组 32 个不放回候选。在一个 checkpoint 内，三组对**截断深度 × 来源时段**的每个单元有完全相同的候选数。来源时段为 reset 当步、1–16 步、17–64 步及 65 步以后。组间匹配在恢复和收益观测之前完成。
- 从 32 个独立来源 episode 起，以 16 个为一批扩充。达到目标后即停止生成；上限 512 个，若仍不足就使用可匹配的实际数量并标记。所有来源分块可恢复。不会为补入通过 guard 的候选而丢掉已选的拒绝样本。
- 每个候选两次单独恢复到同一物理状态，校验时间、控制、core 和两臂完整 MuJoCo integration state。根节点复用同一 latent，直接赋予首动作。A、B 使用独立首动作抽样与共同的后续随机数；轮换执行顺序。对每个有完整分支的模型额外执行一次同首动作控制，验证奖励序列和最终物理状态完全一致。
- 分别保存恢复拒绝、A/B 续跑拒绝和原始奖励。每个窗口只对两臂均达到该窗口的配对计算收益差；真正提前终止按吸收态计零，guard 拒绝单列。报告尝试数、根通过数及双臂完成数。

## 统计与边界

按 checkpoint 给出各档配对均值、高正分减普通正分、普通正分减非正分。按任务对有可比结果的训练 seed 等权汇总，同时报告 seed 数和逐 seed 数值。对固定模型，以来源 episode 为单位联合重采样 10,000 次，得到 95% 描述性区间。各窗口共享轨迹，区间不作多重比较校正。另检查 guard 筛选后的共同深度及时段，以辨别差异性拒绝的影响。三个任务分别解释。

上一轮 CPU 的 Finger Spin seed 1 只匹配深度；本轮同时匹配来源时段，且重跑 GPU 随机采样、guard、首动作以及全部配对。历史 CPU 数值是参照，不计作第十个模型。本诊断衡量候选的首动作收益，未测重新训练后的最终得分。

## 文件及复核入口

运行清单、产物与分阶段日志保存在 `logdir/diagnostics/paired_adv_multi_20261124/`。每个模型独立保存 `guard.json`、候选分块、`selection.json`、两臂逐步奖励 `pairs.json` 和最终状态 `outcome.json`。guard 未放行时只生成相应阶段产物。冻结 checkpoint 的 SHA-256、源代码哈希与软件版本见 [manifest.json](../../logdir/diagnostics/paired_adv_multi_20261124/manifest.json)。

在仓库根目录用 `.venv/bin/python` 运行。设置 `PYTHONPATH=.`、`TMPDIR=/mnt/phx2/tmp` 及同值的 `TMP`、`TEMP`，并将 OMP、MKL、OpenBLAS 的线程数固定为 1。`launch_cases.py` 按 `CUDA_VISIBLE_DEVICES=6` 或 `7` 选择对应队列；单个模型入口为 `run_checkpoint.py TASK SEED guard|pool|pairs`。阶段按上述顺序运行。已有候选块按唯一模型身份复用，已完成模型在队列中自动跳过。`summarize.py` 从九份最终状态和原始奖励重算汇总，在 CPU 上执行。
