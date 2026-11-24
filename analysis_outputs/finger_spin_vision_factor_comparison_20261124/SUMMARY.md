# finger_spin vision：完整 CC/CQ × adv-off/pos × eps0/0.05 比较

已加入 CC_recoff_wasser_symlog_advoff_f64_H15 和 CC_recoff_wasser_symlog_advpositive_only_f64_H15（1122批次）。现有八个实验组合，覆盖完整 2×2×2 设计；baseline 和 CC, raw32 不参与因素比较。每组 seeds 0/100/200，H15，最终周期 eval 在 1M 环境步。

## 全部结果

| 方法 | 最终均值 | seed 样本 SD | 归一化学习曲线面积 | 最后5次 eval 均值 |
|---|---:|---:|---:|---:|
| CC eps0.05 adv-off | 870.17 | 186.34 | 822.20 | 864.17 |
| CC eps0.05 adv-pos | 874.23 | 187.87 | 799.31 | 871.26 |
| CQ eps0.05 adv-off | 761.97 | 193.07 | 709.75 | 760.55 |
| CQ eps0.05 adv-pos | 580.77 | 77.57 | 542.83 | 581.11 |
| CQ adv-off | 639.37 | 26.82 | 599.06 | 639.96 |
| CQ adv-pos | 842.87 | 192.25 | 730.21 | 841.22 |
| CC adv-off | 769.07 | 183.01 | 707.16 | 766.54 |
| CC adv-pos | 870.80 | 186.50 | 798.61 | 871.35 |

## CC 与 CQ

| 条件 | CC | CQ | CC−CQ | 相对变化 |
|---|---:|---:|---:|---:|
| adv-off · ε=0 | 769.07 | 639.37 | +129.70 | +20.29% |
| adv-pos · ε=0 | 870.80 | 842.87 | +27.93 | +3.31% |
| adv-off · ε=0.05 | 870.17 | 761.97 | +108.20 | +14.20% |
| adv-pos · ε=0.05 | 874.23 | 580.77 | +293.47 | +50.53% |

图：cc_vs_cq.png。逐 seed 差值保存在 paired_seed_differences.csv。

## adv-off 与 adv-pos

| 条件 | off | pos | pos−off | 相对变化 |
|---|---:|---:|---:|---:|
| CC · ε=0 | 769.07 | 870.80 | +101.73 | +13.23% |
| CC · ε=0.05 | 870.17 | 874.23 | +4.07 | +0.47% |
| CQ · ε=0 | 639.37 | 842.87 | +203.50 | +31.83% |
| CQ · ε=0.05 | 761.97 | 580.77 | -181.20 | -23.78% |

图：adv_off_vs_pos.png。逐 seed 差值保存在 paired_seed_differences.csv。

## epsilon 0 与 0.05

| 条件 | eps0 | eps0.05 | eps0.05−eps0 | 相对变化 |
|---|---:|---:|---:|---:|
| CC · adv-off | 769.07 | 870.17 | +101.10 | +13.15% |
| CC · adv-pos | 870.80 | 874.23 | +3.43 | +0.39% |
| CQ · adv-off | 639.37 | 761.97 | +122.60 | +19.18% |
| CQ · adv-pos | 842.87 | 580.77 | -262.10 | -31.10% |

图：epsilon_0_vs_005.png。逐 seed 差值保存在 paired_seed_differences.csv。

## 观察

- CC 的 adv-pos 效应取决于 epsilon：eps0 时提高约 101.73 分，eps0.05 时仅提高约 4.07 分。
- CC 的 epsilon 效应也取决于 advantage：adv-off 提高约 101.10 分，adv-pos 仅提高约 3.43 分。后者的学习 AUC 也几乎相同（798.61 → 799.31）。
- CC eps0.05 adv-off 学习过程较快，AUC=822.20；CC eps0 adv-pos 与 CC eps0.05 adv-pos 最终均值都约 871–874，AUC约799。
- CQ 的方向反转保持不变：eps0 时 pos 比 off 高约203.50分，eps0.05时 pos 比 off 低约181.20分。
- 部分均值变化来自不同种子进入高分/低分平台：例如 CC adv-off 从 eps0 到0.05，seed变化约为[+320.90,+307.70,−325.30]；不能把平均提升理解为每个seed均提高。
- 八个组合中 CC 均值高于对应 CQ，但 CC 为五个分类头，CQ为分类+分位两个成员，结构/成员数不完全匹配。

## 统计与限制

最终分数为每个seed最后的episode/eval_score（10 episodes的平均），再对三个训练seed取平均。AUC为每个seed的eval曲线对env steps做梯形积分，除以1M；尾部均值为最后五次eval。图中阴影沿用原图总体SD（ddof=0），CSV的final_sample_sd明确为样本SD（ddof=1）。

这是单任务、三个训练seed的描述性比较，没有显著性结论；相同seed标签不保证加入bypass后的随机数轨迹相同。保存配置的主要训练预算与环境条件已核实，缺少各进程启动时完整源码快照。没有修改生产代码或启动新训练。
