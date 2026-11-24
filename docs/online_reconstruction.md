# 在线物理 decoder 与安全重建采样

两个开关默认关闭，原有 checkpoint 和不启用功能的路径保持兼容。首版覆盖
`finger_spin`、`hopper_hop`、`quadruped_run`、`walker_walk` 的 proprio/vision；
重建分支损失支持 `model.rep_loss=dreamer` 和 `r2dreamer`。

## 分阶段启用

`uv_run.sh` 和 `run.sh` 顶部通过一个 `dyn_rec` 参数选择模式，默认 `off`。
与其他超参数一样直接修改脚本顶部赋值：

```bash
dyn_rec=on # on / decoder_only / off
```

| 模式 | 在线 decoder | 截断重建采样 |
|---|---|---|
| `on` | 开启 | 开启 |
| `decoder_only` | 开启 | 关闭 |
| `off` | 关闭 | 关闭 |

`on` 要求 `enable_dny_trunc=true`；三个模式均不改变 `grad_to_wm=false` 的默认值。
直接通过 Python/Hydra 开启重建也会校验依赖：必须启用 physics decoder 和动态截断，
且 `dynamic_trunc.min_horizon < imag_horizon`，representation 必须是 `dreamer` 或 `r2dreamer`。
不满足时在创建环境前报错；直接调用模型的 `configure_reconstruction()` 也使用同一校验。
修改后执行 `bash uv_run.sh`。`METHOD_TEMPLATE` 显式包含 `_dyn_rec{dyn_rec}`，
按所选模式生成实验目录名。模式传入每个 tmux worker，并映射为底层
`model.physics_decoder.enabled`、`reconstruction.enabled` 两个布尔配置。
临时文件使用 `/mnt/phx2/tmp`。
启动会按脚本当前 tasks、seeds 和 GPU_MAX_JOBS 批量运行，启动前核对这些设置。
开启重建仍需达到默认100,000 env steps并通过安全门槛，才会调度重建分支。

先只训练 decoder，在现有训练命令后添加：

```bash
model.physics_decoder.enabled=true
```

`grad_to_wm=false` 为默认：从当前 minibatch 的 posterior feature detach 后，
用独立 Adam 更新 decoder。需要辅助监督世界模型时显式添加
`model.physics_decoder.grad_to_wm=true`；此时联合 backward，两个优化器使用同一个
AMP GradScaler，分别 unscale、裁剪和 step。
联合物理损失在进入编译函数之前验证 float64 标签和有限值，编译区域内保持 batch 形状固定。
有效行掩码只参与统计量和损失的归约；不通过布尔索引压缩 batch。没有有效行时返回零损失，
EMA 和更新计数保持不变。R2 的相关矩阵同样使用固定形状的掩码计算，保留样本方差的 `n-1`
分母；不足两条有效样本时返回零损失。AMP 下 R2 统计量使用 float32 累加，因而不保证与旧实现逐位一致。

完整接入使用：

```bash
model.physics_decoder.enabled=true reconstruction.enabled=true
```

开启后仍须先通过本次运行的普通交互标定/验证。不会额外创建环境，不会自动启动实验。

## 数据、精度与 checkpoint

`reconstruction/environment.py` 在 Dtype wrapper 之外，以独立 RPC 返回同一时刻的
`qpos + qvel + act`，存入 replay 的 `physics/core`，保留原始 float64。
它不属于 observation space，encoder 和 actor 无法把标签作为观测输入。
`physics/context` 只用于候选恢复；图片仍是原来的 uint8 数据。

Decoder 为两层 256 单元 SiLU MLP，Adam lr=1e-3，loss scale=1，梯度范数上限100。
参数、输入提升后的计算、标签、损失、EMA统计和 Adam 一、二阶矩均为 float64；
世界模型继续使用原来的 AMP。EMA decay=.99，尺度下限1e-3，只从训练 minibatch 更新。
周期 hinge 使用 sin/cos，四元数使用符号不变的方向损失。推理不更新统计量。

`update_statistics()` 显式禁止 `torch.compile`，使用 eager 更新归一化统计量；
这是对 finger/hopper 目标统计融合 kernel 的 Triton 编译错误的局部规避。
decoder 的前向和 loss 仍可编译，`grad_to_wm=true` 时梯度继续回到 RSSM/encoder。
统计公式、float64 精度、有效行掩码和每个有效 batch 一次 EMA 更新的顺序保持不变。
初始化使用隔离 RNG；候选池使用独立 NumPy Generator。

`latest.pt` 包含 decoder 参数、EMA统计、schema 摘要及独立 optimizer 状态；
完整 schema 同时写入 checkpoint 的 `physics_schema` 和 `.hydra/config.yaml`。加载时拒绝 schema/float64 不匹配。
这仍然是原仓库的模型/优化器保存机制，**不是完整在线训练断点恢复**：
环境、replay、候选池和调度器没有跨进程恢复接口。

## 穿模和关节限位

同一批普通环境槽的前50,000 env steps 标定，随后50,000 env steps验证，
两段均计入原有预算。对每个几何对，每积分子步检查正穿透深度；
阈值=max(1.25×正穿透深度99.9%分位数, 特征尺寸×1e-3)。
这里的特征尺寸为两几何各自最大 size 分量的较小者；平面取移动几何的尺寸。
没有正接触样本的几何对使用下限。

只检查 MuJoCo 允许的碰撞几何对，遵守碰撞位掩码、body exclude、同刚体/焊接刚体与父子过滤设置；
显式 contact/pair 按 MuJoCo 规则优先。被过滤的几何对不做额外距离查询，穿透深度取 MuJoCo 实际生成的接触记录。
当前四任务使用原始几何体；遇到未支持的 mesh/hfield/SDF 关键对时禁止重建。
诊断使用独立 MjData，执行位置/碰撞计算，不推进主环境，
不改主环境 warmstart。保留 dm_control 的 step2 → step → step1 顺序及任务回调。

受限铰链和滑动关节以 MuJoCo 的 `jnt_range` 为初始范围。标定时按关节汇总各普通槽在策略步末的
最小、最大位置，将普通轨迹实际出现的软限位偏差纳入允许范围。验证开始时冻结这些上下界。
验证按策略步计数。任意积分子步穿透超阈，或策略步末关节越界，该策略步计一次误拒，误拒率必须≤1%。
失败时继续普通采样并记录原因，不放宽阈值。阈值冻结后不使用重建数据调整。
`reconstruction_guard.json` 保存几何对、版本/模型/积分设置签名、阈值与验证状态。
`profile.joint_ids`、`profile.joint_ranges` 和 `joint_bounds` 分别记录关节 ID、模型标称限位和实际准入范围。

预测关节位置在写入仿真前检查，之后每个重建策略步结束时再次检查。越界以 `joint_limit` 拒绝整段，
记录关节 ID、名称、位置及冻结的上下界。恢复时还检查 float64、有限数值、四元数、上下文兼容性和穿透。
重建分支只在恢复瞬间及随后前5个策略步内检查穿透，第5步仍逐积分子步检查，第6步起关闭几何检查。
该步数相对本次恢复起点计数，不是来源 episode 的步数，也不是底层积分子步；每次恢复重新计数。
第6步以后仍保留动作、状态、观测与奖励的有限数值检查。普通轨迹的标定/验证阶段仍逐积分子步检查。
恢复失败直接普通 reset，不循环重试。续跑失败立即结束分支，整段丢弃。
每次失败追加一条 `reconstruction_rejections.jsonl`：包括稳定原因码、环境槽、训练步、来源、
恢复或续跑阶段，以及本次分支的策略步（恢复点为0，随后为1、2……）。穿模失败还记录
超阈几何对的 ID/名称、实际深度和该对阈值；多对同时越阈时报告绝对超阈量最大的一对。
这些字段复用本次检测结果，不增加几何查询。底层物理异常的原始消息也随记录保存。
这是异常穿透门槛，不保证所有视觉网格零交叠，也不把全部负接触距离当成错误。

## 分支与 replay

- `is_branch` 只标分支根；`is_recon` 标整个片段。
- 根 latent 复用 replay 的 `stoch/deter`，由 `is_branch` 标记并禁止 latent 回写覆盖。
  采样时仅为当前 batch 构造 `branch_stoch/branch_deter`，保持 RSSM 接口不变。
- RSSM 在窗口任意位置遇到根时，最终 latent 直接采用 detached seed；普通 is_first 仍清除旧历史。
  为保持编译图和 batch 形状固定，先对整个 batch 计算 posterior，再用 `torch.where` 覆盖根位置的
  latent/logits；根的普通计算结果被丢弃，不参与状态接续及根节点监督。
- 首动作使用候选动作；真实下一观测到达后，当前策略 posterior 闭环采样。
- 根的虚构入边、占位奖励、观测/KL/物理标签监督被屏蔽；根之后的真实转移仍训练。
- `reserve/commit/discard` 保持二维按槽布局。未完成/失败位置不可采样；提交检查位置代际。
- 采样检查整个 T+1 窗口，拒绝未提交数据及环形时间跳跃。样本不足时保留更新额度。
- 到达分支长度仅设置 is_last；不伪造 is_terminal。普通重置/分支跳跃不传播回报。
- 普通环境步异常并回退到 reset 时，replay 将该槽最后一次成功采集的状态标为 `is_last`，
  保留其非终止 bootstrap。随后记录的 reset 行是新 episode 的起点。
- Controller 集中处理分支启动和收尾：提交或丢弃 replay 后，统一释放预算预占及活动候选。
  训练结束时丢弃未完成事务；重复调用关闭不会重复计数。环境计步和 replay 事务仍各自维护职责。

上下文从真实起点的时间、计步、任务属性和已知字段，加上想象动作链构造。
不读取截断时刻的未来真实快照。分支长度受来源 episode 剩余时间限制。

## 候选与交互混合

只有普通来源、实际发生截断、边界处 full_adv>0 的候选可以入池。
保留已有 normalized `imag_adv_full` 日志；内部 raw full_adv 不另写同名重复日志。

| 参数 | 默认值 |
|---|---:|
| 候选容量 / Top-K | 1024 / 32 |
| 候选有效期 / 刷新周期 | 128 / 8 次更新 |
| 单次去重后最大新增 | 64 |
| 标准化 deter 余弦相似度阈值 | 0.98 |
| 首动作 RMS 差阈值 | 0.1 |
| 重建比例上限 / 同时重建槽上限 | 10% / 2 |
| 分支最大策略步 / 同槽连续分支上限 | 64 / 2 |
| 额度上限 | 128 策略步 |

先过期淘汰和近重复合并，保留较高 Adv；再从排名前K的候选中均匀随机、无放回选取。
标准化 latent、范数与首动作在每次入池调用内缓存，余弦相似度按64个新候选分块计算；
候选仍按 Adv 从高到低逐个判定，后续候选不会提前参与去重，缓存不跨在线归一化更新复用。
不限制同一真实来源起点的候选数量；只有近重复合并、有效期和全局容量会淘汰已有候选。
相似度只是候选多样性启发式，不是恢复质量保证。

门槛通过且达到100,000 env steps后，从零额度开始：每9个普通策略步挣1个重建步。
只在槽空闲时调度，不中断普通 episode。启动前预占额度，提前结束只退未执行部分。
额度不足64时可启动较短分支；无候选、额度或并发位置时普通 reset。
失败/丢弃分支已经执行的动作仍计入交互步数；纯恢复查询不计步。

不提高重建数据的 replay 权重。日志包含交互比例、训练有效步占比、拒绝原因、
穿透深度、整段丢弃率、候选过期/合并、候选相似度、预算额度和调度回退。
重建片段分数单列为 `reconstruction_episode/*`，不混入普通 `episode/*`。
训练结束输出 `reconstruction_summary.json`。

## 验证入口

### DMC vision 训练中的重建可视化

`dmc_vision` 使用图像 encoder、Dreamer 原生 image decoder，并开启在线物理 decoder 时，
训练默认每 **100,000 个控制台 Step** 生成一次并排图集。Step 与训练预算相同，汇总所有采集槽，
包含 action repeat；不是优化器更新次数或单个环境的步数。首次在达到/越过100k时生成，随后为200k、300k……。
该功能也支持 `dyn_rec=decoder_only`，不依赖重建 guard 放行。`dyn_rec=off` 没有物理 decoder，默认不生成。
Proprio、其他环境套件，以及没有原生 image decoder 的 representation 不生成此图集。

输出位于各自训练目录：

```text
reconstruction_visualization/
  README.md
  index.html
  step_000100000/
    comparison.png
    README.md
    manifest.json
    samples.pt
  step_000200000/
    ...
```

每一对左侧是 **想象 feature → 在线物理 decoder → qpos/qvel/act → 仿真截图**，
右侧是 **同一 feature → 原生 image decoder RGB**。默认四组列为想象第8、10、12、14步，
每100k步进行 **5次想象重建实验，合成一张5行图片，每次实验占一行**。
优先使用当前最前面的五个普通、非末帧环境槽，属于同一模型seed，不是五个模型seed。
普通环境起点不足五个时循环使用可用起点，每行独立采样想象动作与潜在状态，仍做满五次；
不会复制已生成的图片来补行，也不会额外创建采集环境。没有可用普通起点时延后到下一个可用采集帧。
若想象 horizon 较短，保留可用的请求深度；全部不可用时展示 horizon 对应深度。
不按 Advantage、重建误差或 guard 是否接受挑选样本。

图集沿用 `physics_probe_stage5_three_groups_20261106/comparison_images` 的左右链路。
区别是在线直接从采集器当前 posterior latent 生成一条共享想象轨迹，不读取旧离线 probe 权重，
也不需要 proprio 的 observation→state 展示 decoder。左右都不是未来真实画面，图集不是固定测试集精度评估。

物理截图使用对应采集 worker 的独立 model/data 副本，沿用相机 ID；只恢复预测核心状态，
已知起点上下文中的时间与上一 control 依据想象深度/动作链解析推进，**不执行仿真动作**。
渲染后核对真实环境 integration state 和 model 没有变化。想象使用隔离的 CPU/当前 CUDA RNG 状态，
不更新模型参数、normalizer 或 replay，也不额外调用 `obs_step`。
原生64×64像素用最近邻放大到320×320；物理截图保留原始320×320像素。

穿模 guard 不参与静态图筛选，无效/渲染失败格明确标记并保留原因。
完整共享feature、动作链、float64预测状态和两路像素保存在 `samples.pt`，相机、来源、真实训练Step、
模型更新数和失败原因记录在 `manifest.json`。整次图集失败会写 `error.json` 并打印错误，训练继续；
同一里程碑不会在后续每个采集步反复重试，也不会覆盖已有图集。

可通过 Hydra 调整或关闭：

```bash
trainer.reconstruction_visualization.every=100000
trainer.reconstruction_visualization.origins=5
'trainer.reconstruction_visualization.depths=[8,10,12,14]'
trainer.reconstruction_visualization.enabled=false
```

默认启用条件随 `model.physics_decoder.enabled`，随后进一步检查是否确实是 DMC vision。
无需修改 proprio 的启动配置，也不会自动启用物理 decoder。修改只作用于新启动的训练进程。

### 回归与接线检查

```bash
TMPDIR=/mnt/phx2/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl \
  .venv/bin/python -m unittest discover -s tests -p test_online_physics.py -v

# 仅手动运行的小型 GPU 接线测试；先核对 GPU6/7 的实时资源。
TMPDIR=/mnt/phx2/tmp CUDA_VISIBLE_DEVICES=6 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=6 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=. .venv/bin/python tests/smoke_online_reconstruction.py

# 小型图集/EGL验收：未训练CPU模型，五行、每行四对静态截图，不运行训练。
# 先检查 GPU6 的实际占用；输出目录中 Step=2 是调度测试，非真实训练进度。
TMPDIR=/mnt/phx2/tmp CUDA_VISIBLE_DEVICES=6 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=6 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
.venv/bin/python tests/smoke_reconstruction_visualization.py --output logdir/visualization_smoke
```

接线测试用真实核心状态作为恢复成功路径的 oracle fixture；生产代码始终调用 learned decoder。
测试通过不等于重建精度或探索收益通过，正式精度、阈值误拒率与收益仍需实际训练评估。

replay 仅保留原有一份 `stoch/deter`，普通位置是可更新缓存，分支根是不可更新种子。
相比首版重复存储，默认 size12M、50万行、float32 latent 时减少约4.77 GiB常驻显存。
当前 batch 的分支种子张量仍有小量临时开销，float64 标签/上下文保持不变。
修改仅对新启动进程生效，不会释放正在运行的旧进程已分配的存储。

RSSM 的训练扫描不再按根标记执行 `nonzero`、动态缩小 batch 或 `index_copy`。
旧路径遇到根后会把长序列拆成小图；在 `torch.compile(mode="reduce-overhead")` 下，
这些图的 CUDA Graph Trees 录制及全量 GC 可引入显著 CPU 停顿。
固定形状路径仍保留根 seed、历史梯度切断和原有损失 mask。
无根的 eager 扫描与普通路径的输出及随机数消耗逐元素一致；含根时会计算并丢弃根的 posterior，
因此与旧动态切分实现的随机数消耗不同。不同编译图之间也不承诺随机样本逐元素相同。


## 模块接口与兼容性

截断重建的独立模块统一放在 [`reconstruction/`](../reconstruction/README.md) 包中，
训练器、Dreamer、replay 和通用环境分发保留各自的接入点。包内模块与职责见该目录的 README。

- `reconstruction/state.py` 是在线/离线共用的状态编码与 MLP 底座，不依赖 probe、环境或训练器。
  `physics_probe.decoder.StateCodec` 仍保留原导入路径；旧 probe 导出和主模型 state_dict 的参数键保持兼容。
- 在线 decoder 使用自己的 `export()/from_export()`，格式标记为 `online_physics_mlp`，
  同时保存 EMA 和归一化超参数；离线 probe 继续使用其原有格式。
- `EnvStepResult` 为进程 RPC 返回值命名，三种采集路径共用 `ParallelEnv._pack_steps()`。
  CPU 结果保持在 CPU，仅 CUDA 目标启用 pinned memory。
- `PhysicsContext` 集中维护紧凑 context vector 的编解码和想象时间推进；replay 的张量布局不变。
- Buffer 通过 `enable_transactions()`、`has_pending()`、`retention_frames()` 提供重建所需查询。
  Controller 不直接读取其底层 storage。
- Dreamer 提供 `configure_reconstruction()`、`take_reconstruction_candidates()`、
  `candidate_distance_statistics()`、`decode_physics()` 和 `act_with_seeds()`；
  latent 拆解由 RSSM 的 `state_from_feat()` 负责。
- GeometryMonitor 构造不修改环境。`install_hook()/uninstall_hook()` 明确管理 hook 的唯一所有权，
  `install_thresholds()` 只安装阈值。重复 setup 不额外 reset、不消耗新的环境随机数。
- 训练器负责保存诊断文件；Controller 只返回状态/指标并管理采集流程。
  视频日志遇到 `ReplayNotReady` 会跳过本次视频，训练更新额度仍按原规则保留。
