# hopper_hop vision：评估结果与 keep rate 总表

共八组新实验及原有 baseline、CC, raw32，总计十组、三十次完成运行。Seeds 0/100/200，H15，训练预算1.01M环境步；最终周期eval在1M步，每seed评估10个episodes。

## 最终结果

均值与标准差在三个训练seed之间计算。标准差使用ddof=0，与finger_spin vision图及结果表一致。

| 方法 | 最终eval均值 | 标准差（ddof=0） |
|---|---:|---:|
| baseline | 329.49 | 14.63 |
| CC, raw32 | 369.78 | 56.54 |
| CC adv-off | 270.68 | 16.16 |
| CC adv-pos | 201.29 | 143.25 |
| CC eps0.05 adv-off | 332.95 | 10.79 |
| CC eps0.05 adv-pos | 398.07 | 126.99 |
| CQ adv-off | 341.79 | 4.20 |
| CQ adv-pos | 311.99 | 32.24 |
| CQ eps0.05 adv-off | 365.38 | 40.98 |
| CQ eps0.05 adv-pos | 310.24 | 36.54 |

## keep rate 与平均保留步长

每个seed先对全程已记录训练点取平均，再对三个seed等权平均。截断组每seed201个记录点，使用实际post-bypass keep rate；baseline关闭截断，固定100%。保留步长=15×keep rate，不含最后的bootstrap state。

| 方法 | Keep rate | 平均保留步长 |
|---|---:|---:|
| baseline | 100.00% | 15.00 |
| CC, raw32 | 94.05% | 14.11 |
| CC adv-off | 95.27% | 14.29 |
| CC adv-pos | 97.24% | 14.59 |
| CC eps0.05 adv-off | 96.17% | 14.43 |
| CC eps0.05 adv-pos | 97.46% | 14.62 |
| CQ adv-off | 83.94% | 12.59 |
| CQ adv-pos | 88.86% | 13.33 |
| CQ eps0.05 adv-off | 83.78% | 12.57 |
| CQ eps0.05 adv-pos | 91.20% | 13.68 |

图：figures/dmc_vision/eval_hopper_hop_vision.png。各组原始路径、config、指标来源行号及SHA256在summary.json；单seed结果在per_seed.csv。图中保留完整101个eval点，显示三个seed的均值与总体SD，不做平滑。

这些是三个训练seed的描述性统计，图中或表中的较高均值不能直接解释为显著提升。
