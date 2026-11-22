# 截断重建代码审查

2026-11-22，基于工作区 HEAD `645adcb` 及当时未提交的 trajectory bypass 修改。审查覆盖候选、MuJoCo 恢复、采集、replay、价值目标和采集 worker 的可选诊断。以下案例均使用 CPU，未修改训练代码。

## 1. 超出关节限位的恢复状态可以进入 replay

恢复入口校验 dtype、形状、有限值和四元数，随后把预测的 qpos/qvel/act 写入 MuJoCo。几何 guard 检查接触对的穿透。有限铰链的角度可以明显超出模型的 `jnt_range`，同时满足所有现有准入条件。MuJoCo 的软限位会在后续积分中纠偏，这些纠偏动作产生的转移也会用于训练。[恢复入口](../../reconstruction/environment.py#L226) · [穿透统计](../../reconstruction/guard.py#L114) · [事务提交](../../reconstruction/controller.py#L357)

用 1120 的 CC、adv-off、proprio、seed 1 对应任务冻结阈值，在普通 reset 的真实 core 上仅改一个关节坐标，之后执行六个零动作。渲染替换为固定图像，物理积分、guard、计步使用真实代码。

| 任务 | 关节 | 配置上限（rad） | 注入值（rad） | 恢复点最大穿透 | 六步分支结果 |
|---|---|---:|---:|---:|---|
| finger_spin | proximal | 1.920 | 2.420 | 0 | 正常结束 |
| hopper_hop | hip | 0.175 | 0.675 | 0 | 正常结束 |
| quadruped_run | yaw_front_left | 0.873 | 1.373 | 0 | 正常结束 |

另在两槽 controller fixture 中以同一 Finger 上限偏差替代 decoder 输出，三步后 `committed_branches=1`，对应行全部 ready。建议记录每个受限关节的超限量，先用普通轨迹量化软限位的正常偏差，再决定恢复容差。本例证明准入路径，线上 decoder 产生这类状态的频率仍需实测。

## 2. 普通轨迹异常 reset 会把此前有效转移的价值目标压低

重建打开时，普通环境步也走异常回退分支。异常会直接返回普通 reset 的观测、零奖励和 `done=False`。前一条有效记录仍为 `is_last=False`，两侧记录都已提交。在真实 controller/replay 中注入一次普通步错误后，连续四行的 `is_first=[1,0,0,1]`、`is_last=[0,0,0,0]`、`ready=[1,1,1,1]`。[环境回退](../../reconstruction/environment.py#L322) · [记录](../../reconstruction/controller.py#L351)

repval 在新起点处把 term 设为 1，屏蔽虚构入边的直接 loss，但上一条真实转移的 λ-return 仍可能递推到这个零回报。用实际递推函数取折扣 1、λ=0.95、有效奖励 2、边界 bootstrap 10，当前有效目标为 2.5，将最后有效行标记为时间截断后为 12。建议按槽记录异常中断，在最后可信状态停止递推并保留 bootstrap，同时继续屏蔽跨 reset 的入边。已有 `is_last` 的正常结束，以及 pending 整段丢弃的分支，与这个触发条件不同。[repval 边界](../../dreamer.py#L901) · [λ-return](../../dreamer.py#L991)

## 3. 可视化 RPC 异常可以终止训练采集 worker

每个深度的渲染错误有局部捕获。输入校验、创建物理副本等位于该捕获之外。错误传播到进程 RPC 后，worker 回传 traceback 并退出。主进程可视化层即便捕获异常并记录 `error.json`，下一轮采集也会失去对应环境。[渲染入口](../../reconstruction/environment.py#L66) · [主进程异常处理](../../reconstruction/visualization.py#L102) · [worker 退出路径](../../envs/parallel.py#L276)

用真实的 spawn worker 创建 Hopper 环境，先成功读取 schema，再向可选渲染 RPC 传入形状错误的 core。worker 接收方返回 `ValueError`，进程退出，下一次 schema RPC 返回 `Lost connection to worker`。建议在 worker 的可选诊断 RPC 边界返回结构化错误，保留可正常使用的环境。若检测到训练环境确实被修改，继续让该类故障向训练器传播。

## 4. guard 的阈值和放行结果可能取决于槽遍历顺序

控制器在发出整批请求前固定 phase，然后逐槽调用 `observe`。计数一旦跨线，就在批次中途冻结阈值或宣布验证失败。该批剩余标定观测仍累加计数，其正穿透样本不会进入已冻结的阈值。验证一旦失败，剩余报告也会被跳过。[控制器分发](../../reconstruction/controller.py#L277) · [guard 状态转移](../../reconstruction/guard.py#L220)

小预算边界案例中，相同四个标定样本仅交换最后两项，阈值分别为 0.0125 和 1.122775。验证预算为三个策略步、容许率 25% 时，同一批的四个结果中有一次越阈，换序后分别得到永久失败（1/3）和放行（1/4）。这些是用于暴露边界的缩小参数。默认预算的一个历史 run 同样记录了 50,016 个标定步与 50,016 个验证步，未证明它的放行结论发生翻转。建议按整批汇总后一次转阶段，冻结阈值、判断误拒率和导出计数都使用同一批数据。[历史计数](../../logdir/CC_recon_wasser_symlog_advoff_f64_H15/dmc_quadruped_run_proprio_s1_1120/reconstruction_summary.json#L30)

## 5. 空的想象前缀仍把第一步想象奖励传给 replay critic

`min_horizon=0` 是合法配置。某条轨迹的掩码全零时，policy 和 imagined-value 的损失权重为零，但 replay bootstrap 始终取 `ret[:, 0]`。该值仍包含被裁掉的第一步预测奖励与下一状态的折扣价值。[边界掩码](../../truncation.py#L291) · [replay bootstrap](../../dreamer.py#L894)

在实际 `_cal_grad` 的 CPU fixture 中固定随机种子，把八条轨迹的保留比例均设为零，仅将第一步想象奖励加 7。八个 replay bootstrap 均增加 7，replay λ-return 的最大变化约为 6.979。建议空前缀直接使用起点 critic 值，保留正常 replay 学习，并用“扰动被裁掉的奖励，replay target 保持相同”验收。默认 `min_horizon=8` 的实验不触发。[现有空掩码测试](../../tests/test_value_ensemble.py#L1095)

## 6. 抽中来源时间耗尽的候选，会浪费当前空闲槽

调度先随机选候选并移出池，之后才检查 `remaining_steps`。若所选来源没有剩余步数，即使同一 Top-K 中有可用候选，当前槽也直接回到普通 reset。两候选、一个空闲槽、预算充足的 fixture 得到请求 `None`，池内还留着一个可用候选。普通 episode 开始后，该槽要等到下次结束才会再调度。建议先过滤来源剩余时长，再从可执行候选中均匀抽取。[调度](../../reconstruction/controller.py#L241) · [移出候选](../../reconstruction/controller.py#L119)

## 7. 候选生成和搬运在 guard 永久失败后仍继续

候选刷新只依赖重建配置和更新次数。截断生效时，模型仍做 top-k 并建立 feature/action 数据包；controller 把各字段复制到 CPU，然后才过滤无效分数和执行去重。guard 永久失败时，调度永远不能消费这些候选。即使 guard 成功，一个已有的 Quadruped CC、adv-off、proprio、seed 1 运行也记录了 853,484 次入池、852,255 次过期、202 次实际恢复尝试。该记录反映候选周转，不足以换算吞吐损失。建议先停止永久禁用后的候选刷新，再量测有效候选比例和拷贝开销，保留通过 guard 前必要的短期预填充。[刷新开关](../../dreamer.py#L574) · [打包](../../dreamer.py#L831) · [CPU 接收](../../reconstruction/controller.py#L367) · [历史运行汇总](../../logdir/CC_recon_wasser_symlog_advoff_f64_H15/dmc_quadruped_run_proprio_s1_1120/reconstruction_summary.json#L16)
