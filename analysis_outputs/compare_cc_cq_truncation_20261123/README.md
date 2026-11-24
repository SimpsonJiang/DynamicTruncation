# compare C-C and C-Q.png 截断比例统计

原图四种方法、四个 proprio 任务、seeds 1/42/100，共 48 次运行；新增四组 eps0.05 在 finger_spin、hopper_hop、quadruped_run 上各三个 seeds，共 36 次运行。汇总现有 84 次运行、28 个方法/任务组合。原组使用 `logdir/diagnostics/compare_cc_cq_20261108/scores.json` 的来源路径，eps 组使用 `logdir/diagnostics/ve_wasser_candidates_20261106/scores.json` 的来源路径，均不按父目录通配混入其他重建、GRAD、vision 或重试实验。

主表口径：`100 × (1 - train/dynamic_trunc/keep_rate)`。先对每个 seed 全程已记录训练点取算术平均，再对三个 seed 等权平均；不是只取最后一条记录，也不是对所有 optimizer updates 的完整计数。所有运行 H=15。baseline 配置关闭截断，其比例恒为 0%，不依赖缺失的 keep_rate 日志。

| 任务 | baseline | C-C ensemble | C-Q ensemble | C-Q ensemble (preserve high adv) |
|---|---:|---:|---:|---:|
| finger_spin | 0.00% | 14.63% | 12.85% | 4.02% |
| hopper_hop | 0.00% | 8.51% | 13.40% | 12.22% |
| quadruped_run | 0.00% | 9.42% | 8.64% | 10.57% |
| walker_walk | 0.00% | 10.42% | 12.46% | 10.58% |

这是被裁掉的想象步数比例，而不是“发生过截断的轨迹占比”；后一个指标没有被这批日志直接记录。

## 保留率与平均保留步长

每格为 keep rate / 平均保留步长，口径仍为每个 seed 的全程日志均值，再对三个 seed 等权平均。保留步长 = 15 × keep rate，不含最后的 bootstrap state。

| 任务 | baseline | C-C ensemble | C-Q ensemble | C-Q ensemble (preserve high adv) |
|---|---:|---:|---:|---:|
| finger_spin | 100.00% / 15.00 | 85.37% / 12.81 | 87.15% / 13.07 | 95.98% / 14.40 |
| hopper_hop | 100.00% / 15.00 | 91.49% / 13.72 | 86.60% / 12.99 | 87.78% / 13.17 |
| quadruped_run | 100.00% / 15.00 | 90.58% / 13.59 | 91.36% / 13.70 | 89.43% / 13.41 |
| walker_walk | 100.00% / 15.00 | 89.58% / 13.44 | 87.54% / 13.13 | 89.42% / 13.41 |

## eps0.05：三个 proprio 任务

同样先对每个 seed 全程已记录训练点取均值，再对 seeds 1/42/100 等权平均。以下是 trajectory bypass 后实际应用的 keep_rate；平均保留步长仍为 15 × keep_rate。

| 任务 | 实验 | 截断比例 | keep rate | 平均保留步长 |
|---|---|---:|---:|---:|
| finger_spin | CC eps0.05 adv-off H15 | 5.85% | 94.15% | 14.12 |
| finger_spin | CC eps0.05 adv pos H15 | 2.43% | 97.57% | 14.64 |
| finger_spin | CQ eps0.05 adv-off H15 | 12.82% | 87.18% | 13.08 |
| finger_spin | CQ eps0.05 adv pos H15 | 4.77% | 95.23% | 14.28 |
| hopper_hop | CC eps0.05 adv-off H15 | 5.55% | 94.45% | 14.17 |
| hopper_hop | CC eps0.05 adv pos H15 | 4.87% | 95.13% | 14.27 |
| hopper_hop | CQ eps0.05 adv-off H15 | 14.08% | 85.92% | 12.89 |
| hopper_hop | CQ eps0.05 adv pos H15 | 11.14% | 88.86% | 13.33 |
| quadruped_run | CC eps0.05 adv-off H15 | 6.74% | 93.26% | 13.99 |
| quadruped_run | CC eps0.05 adv pos H15 | 3.95% | 96.05% | 14.41 |
| quadruped_run | CQ eps0.05 adv-off H15 | 18.32% | 81.68% | 12.25 |
| quadruped_run | CQ eps0.05 adv pos H15 | 13.58% | 86.42% | 12.96 |

`per_seed.csv` 保留每个 seed 的全程均值、400k–510k 均值和最后一个记录点；`seed_averages.csv` 保留各口径的种子均值和种子样本标准差。`summary.json` 包含来源、SHA256、指标定义和限制。数值已核对 `keep_rate = effective_horizon / 15`，原图各 seed 的最终 eval 也与来源文件一致。

时间窗口会明显影响结果，例如 finger_spin 的 preserve-high-adv：全程为 4.02%，400k–510k 为 0.0214%，最后记录点为 0%。因此引用数字时应保留“全程已记录训练点平均”的口径。
