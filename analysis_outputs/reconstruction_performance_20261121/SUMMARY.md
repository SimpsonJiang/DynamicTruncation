# 截断重建训练性能排查（2026-11-21）

已核对 1120 批次的 36 次完成运行、当前实现及历史 RSSM 诊断。新增内容只有本目录中的只读分析脚本和结果，没有修改训练实现、配置或启动/停止正式实验。

## 结论

当前证据支持“全程附加开销 + 原本较大的更新预算/并发资源竞争”，不支持把本批 5–7 小时的耗时全部归因于分支恢复后的编译崩溃。已确认候选池和 replay 存在可优化的热路径；FP64 decoder、同步和采样重试仍需 CUDA 分段计时才能分摊总耗时。

### 1. 日志没有重现旧的重建后 FPS 崩溃

按每次运行分别计算 20k–90k 与 150k–500k 区间的已记录 FPS 中位数，再在同任务的 12 次运行之间取中位数：

| 任务 | 重建前 FPS | 重建后 FPS | 重建后最低已记录区间 FPS |
|---|---:|---:|---:|
| finger_spin | 25.42 | 24.80 | 20.45 |
| hopper_hop | 24.66 | 24.69 | 19.24 |
| quadruped_run | 24.19 | 23.36 | 16.36 |

这些是 logger 区间 FPS，包含相应区间中的评估/日志等工作，不是单独的网络更新计时。不同日期的旧实验存在并发数、CPU 负载、实现版本等差异，不能作为重建开关的受控速度对照。36 次运行总耗时约 5.43–6.87 小时；最后记录的 deferred_updates 都为 0，不能据此断言没有发生采样重试。

历史 `logdir/dyn_recon/dynrec_rssm_diagnosis_20261108/REPORT.md` 中的动态 `nonzero`/CUDA Graph Trees 问题有独立因果证据，但当前 `rssm.py:142` 已使用固定形状 `obs_step + torch.where`。本次没有对整个训练图运行 CUDA profiler，不能保证没有其他 graph break。

### 2. 候选管线在恢复开始之前就运行，且处理量远大于实际分支量

- `dreamer.py:571` 每 8 次 update 采集一次候选，仅检查 reconstruction 已配置，没有 guard/warmup 条件；compiled 候选分支另检查 truncation_active。
- 1120 配置：batch=16×64、H=15、train_ratio=512、pool capacity=1024、max_insert=64、TTL=128 updates。
- `dreamer.py:817` 仍生成最多 1024 条候选的完整 feature/actions/context；`reconstruction/controller.py:371` 将整个 packet 转到 CPU 并创建 Python Candidate，再执行去重、限额和过期逻辑。
- `CC rec adv-off / finger_spin / seed1` 在 102112 步、重建占比仍为 0 时，已经插入 181781 条候选。全程插入 925158 条，过期 924024 条，提交 280 条分支。高过期率本身不证明算法错误或等量时间浪费，但说明筛选工作的频率很高。
- 此运行最后记录 126244 次 update，对应约 15781 次 refresh。按 float32 feature `[1024,2560]` 估算，每次 feature packet 10 MiB，累计约 154 GiB；不含 action/context。该流量是形状估算，不能据此认定 PCIe 带宽饱和。

在当前实现上做单 CPU、单 BLAS 线程、nice=10 的合成检查：满池 1024 条、incoming=64/1024、每次最多接纳 64 条，insert 中位耗时约 **120.7 / 204.7 ms**。这是独立 CPU 开销证据；输入候选分布和共享主机负载与正式训练不完全相同，不能将它直接换算成训练耗时占比。

### 3. `expire()` 热循环反复访问 OmegaConf，可以在不改变候选规则的情况下减少开销

`reconstruction/controller.py:44`：

```python
keep = [c for c in self.items if update - c.version < self.config.ttl_updates]
```

1024 条记录会重复查询 1024 次配置。`_schedule()` 每次收集循环调用 expire，insert 和 choose 也调用。CPU 合成对照：OmegaConf 配置约 **16.88 ms**，等值普通标量配置约 **0.207 ms**。缓存整个配置的 insert 对照为约 204.7 → 183.1 ms；这两个比值都不是整段训练的加速比。

优先考虑将本次操作使用的 TTL/阈值/配额提取为局部标量，并在重复调用之间避免重复清理。若允许运行时修改配置，应保留该契约。该检查没有更改生产代码。

### 4. Replay 回写有整行读取和多处 CUDA 同步疑点

`buffer.py:136`：

```python
root = self._buffer.storage[(index[0], index[1])]["is_branch"]
```

该顺序先对子 TensorDict 的所有字段做高级索引，随后才选 is_branch。对带 image/stoch/deter 的实际 CPU TensorDict 验证，结果与先取字段再索引完全相同；前者约 74.8 ms，后者约 0.0217 ms。这个对照证明了不必要的数据获取，但 **GPU replay 的耗时及整体收益尚未实测**。

`buffer.py:82` 的事务采样还逐批获取完整样本、检查 `_ready/_generation`、通过 `nonzero()` 压缩有效行并拼接。采样有重试时重复这些工作。CUDA 动态索引/取形状通常带来主机同步；不能只凭代码推算同步占比，也不能把最多 32 次重试写成每次实际重试 32 次。

### 5. 6% 的重建交互不意味着额外工作只发生在 6% 的训练上

- `dreamer.py:562` 对每个 replay update 执行物理标签有限性检查；CUDA Tensor 的 Python bool 会同步。
- `dreamer.py:612` 的 detached physics decoder 每次 update 都做 float64 训练、normalizer EMA、backward、clip 和 Adam；它在 `_cal_grad` 编译函数之外。此批 `grad_to_wm=false`。
- 每次 update 都启用事务采样、branch seed 构造与 root-protected replay 回写，不限于含重建行的 batch。
- 约 126k 次 update、约 16k 次候选刷新是高频全程成本；已执行的重建分支本身只有几百条。
- guard 在前约 100k 环境步执行标定/验证，并在恢复点和分支前五个策略步做检查。普通后期采样及分支超过该窗口后均走 mode=off；不能误说全程每个积分子步都执行额外碰撞查询。
- DMC proprio 原本也渲染 image；它是共同开销，不能全部算作重建新增开销。

### 6. 并发与代码版本限制

该批使用 GPU6/7 每卡 3 作业。一次孤立作业耗时可能下降，但没有同代码、同预算的一卡一作业计时，不能承诺约 2 小时。当前检查时 GPU6/7 都空闲，宿主机 CPU PSI some avg10 约 66.7%、load average 约 136（128 logical CPUs）；这只证明当前共享 CPU 环境有压力，不是过去 36 次运行的连续资源记录。

当前 `controller.py/decoder.py` 文件时间及 d8761cc 提交发生在 1120 批次中途，dreamer.py 当前时间更晚。Git 显示该次重构前的 e3315bb 已有批量候选实现，旧 d074169 则是逐候选重堆叠实现。没有每个作业的源码快照或进程 profiler，不能将历史逐候选约 4 秒的测量作为所有 1120 作业使用的实现。此处 CPU probes 全部针对 **当前源码**；生产日志针对完成的 1120 作业。

## 建议顺序

1. 先做保持行为的工程优化：候选循环缓存标量、减少重复 expire、replay 先选字段后索引，明确维持 greedy admission、分支事务和 seed 梯度语义。
2. 给候选导出/CPU ingest、sample、compiled forward/backward、physics decoder、replay update、env RPC 分别计时；每个阶段包含必要的 CUDA 同步，避免只测异步提交时间。使用有界窗口并记录 profiler 开销。
3. 将 warmup 前候选维护与可用窗口对齐。TTL 只有 128 updates（当前 train ratio 约对应 512 env steps），早期候选不会存活至 100k warmup；激活前保留必要预热窗口，避免直接清空导致首次调度发生变化。
4. 候选 packet 可研究分块/按需搬运，但不能直接把 topk 从 1024 降为 64：去重后的接纳规则可能变化。
5. Decoder 更新降频/减小 batch、降低候选刷新频率、调整并发属于需明确比较口径的设置变化；目前没有执行这些变化。

## 证据和复现

- `log_evidence.json`：36 次运行、最终 summary、阶段 FPS、当前源码 SHA256。
- `run_summary.csv`：每次运行的耗时、阶段 FPS、候选数、分支数和重建占比。
- `cpu_probes.json`：当前源码的有界 CPU 对照和 cProfile。
- `inspect_logs.py`：重新读取已保存日志。
- `cpu_probes.py`：单核、单线程且隐藏 CUDA 的合成检查，30 秒内部 alarm / 45 秒外部 timeout。

第一次 CPU probe 固定到忙碌 CPU0 并使用 nice=19，遭遇明显饥饿，已中断本诊断进程，未操作任何训练。随后选择采样时空闲的 CPU122、nice=10，检查约 9 秒完成。没有新增 CUDA/环境训练实验，没有执行完整 unittest；本次没有生产代码变更。
