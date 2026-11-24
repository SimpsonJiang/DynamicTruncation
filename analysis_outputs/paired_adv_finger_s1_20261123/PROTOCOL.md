# Finger Spin 配对首动作检验

冻结 CC、proprio、seed 1 的 1120 最终 checkpoint。本轮只检验恢复状态上首动作的**短期真实收益排序**。入库、去重、出库的线上逻辑均未修改。

## 设计

- 使用 CPU float32 推理，物理 decoder 和 MuJoCo core 保持 float64。严格加载 checkpoint，以其保存的 physics schema 装配模型。固定 checkpoint 中的阈值 EMA，不更新权重或归一化统计量。使用原 MuJoCo 交互、奖励与 action repeat。proprio encoder 不读取 RGB，因此用固定空图略去渲染。
- 用冻结的随机策略建立新的 guard。8 个普通环境槽连续采集，先标定 50,000 env steps，再验证 50,000 env steps，含 soft joint limit 校准。每个策略步含两次 action repeat，容许误拒率沿用 1%。验证失败不执行实验分支。
- 独立普通 episode 从环境 seed 71000 起，每四个真实策略步取一次真实 posterior 起点。预留 H+K 个剩余策略步，防止边界深度决定某个候选能否完成。每个起点采一次 15 步想象，按乱序 minibatch 使用随机二头均值计算完整 λ-return 与 raw Adv，全部五头计算 symlog Wasserstein。使用 checkpoint 的阈值、最短前缀 8、Adv gate off、bypass 0。只取实际截断边界。
- 每个 checkpoint 单独按全部有效候选的正分第 90 百分位切分。组别为 Adv ≤ 0、0 < Adv < P90、Adv ≥ P90。每组固定 32 个，不放回。每个深度可匹配的数量是该深度三组样本数的最小值，从这些可匹配位置中随机选 32 个深度，然后在各深度及组内均匀抽取。先收集 32 个 episode，深度重叠不足才每次扩 8 个，初始上限 256 个；首批 32 个 episode 只有 49 个截断点、每档仅 4 个深度匹配名额。读出任何配对结果前将候选来源上限扩至 512 个，并启用独立种子的逐批缓存。生成器重启后以相同随机种子重放先前批次，重复数据不进入样本量。所有选择在读取任何配对收益前完成。选样 RNG seed 73001。
- 候选首动作 A 与从相同 latent、相同冻结 actor 重新独立采样的首动作 B 配对。对每个候选分别重复生产恢复流程；验证两臂恢复后的 core、时钟/控制量及完整 MuJoCo integration state。首步直接使用保存的 latent，第二步起按各自的真实新观测作 posterior 更新并闭环采样。每个候选两臂共享后续随机数流，首动作抽样与续跑使用独立种子；交替 A/B 执行次序。
- 主要读数为 16 个策略步环境奖励之和的差值（A 减 B）。4 步和 8 步为预定次要读数。不加末端 critic 估值，不折扣。每个窗口使用两个分支都真实完成该窗口的配对；拒绝、部分轨迹和完成数量另外保存。Finger Spin 每个策略步奖励为 0、1 或 2。报告均值、胜平负、两臂均零数。分组均值与组间差值的 95% 区间按**来源 episode**联合重采样 10,000 次，条件于这次候选选样、这个模型和 guard。

候选生成期间发现三档来源时刻可能不同，因而在配对收益可见前加入一个描述性检查：记录各档来源 policy step 的中位数，并分开列出 reset 当步和之后起点的样本数及 16 步差值。该检查不参与候选筛选、停止规则或主要读数。

## 复现

在仓库根目录设置 `PYTHONPATH=.`，使用项目的 `.venv/bin/python`。输出位于 `logdir/diagnostics/paired_adv_finger_s1_20261123/`。不同代码或模型应使用单独的输出目录，脚本常量指定了本轮输入和输出路径。

```bash
export TMPDIR=/mnt/phx2/tmp TMP=/mnt/phx2/tmp TEMP=/mnt/phx2/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/mnt/phx2/tmp/mpl_paired_adv_finger_s1_20261123
dir=analysis_outputs/paired_adv_finger_s1_20261123
taskset -c 114 nice -n 10 .venv/bin/python -u "$dir/experiment.py" guard
taskset -c 114 nice -n 10 .venv/bin/python -u "$dir/experiment.py" pool
taskset -c 114 nice -n 10 .venv/bin/python -u "$dir/experiment.py" pairs
taskset -c 114 nice -n 10 .venv/bin/python -u "$dir/analyze.py"
```
