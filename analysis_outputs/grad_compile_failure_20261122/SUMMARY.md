# GRADrecon 任务退出诊断（2026-11-22）

## 结论

Finger 和 hopper 在第一次模型更新的 torch.compile/Inductor/Triton 编译阶段失败。定位到在线物理 decoder 的目标归一化统计更新，不是 rollout 穿模检查或最终评估。

全36个组合均启用 physics_decoder.grad_to_wm=true、model.compile=true。核对时 finger 12/12、hopper 12/12 均报相同编译错误；quadruped 12组无此错误，其中6组已完成510k训练和最终10episode评估，其余仍在43万步以上推进。各运行的快照见 status.json。

## 精确复现

从失败日志给出的生成模块提取 kernel，在单CPU上对 A100（cuda:80）离线编译，未初始化 CUDA、未运行 GPU kernel：

|任务|物理编码维数|对应 kernel|编译配置与结果|
|---|---:|---|---|
|finger|7|finger_kernel.py，目标统计更新|XBLOCK=1通过；XBLOCK=8失败|
|hopper|15|hopper_kernel.py，目标统计更新|XBLOCK=1通过；XBLOCK=8失败|
|quadruped|57|quadruped_kernel.py，同类目标统计更新|生成的XBLOCK=64配置通过|

前两项均复现 `RuntimeError: PassManager::run failed`，原生 stderr 给出更精确原因：

```
error: operand #0 does not dominate this use
Pipeline failed while executing [TritonGPURemoveLayoutConversions ...]
```

源 Triton 代码有效，但布局优化后出现先使用、后定义的中间表示，属于当前编译组合的错误。原始 stderr、kernel 源码和配置结果均保存在本目录。

此前怀疑的 sin/cos 编码 kernel 已单独编译通过，不能据此认定三角函数算子不受支持。

## 为什么任务不同

`reconstruction/decoder.py:update_statistics()` 对物理目标的均值和二阶矩做EMA，计算方差，之后 clamp、sqrt、clamp，再写回统计buffer。
Finger/hopper 含一个无限转动关节，物理编码维数分别为7/15；quadruped 为57维并包含四元数处理。不同形状与编码分支使 Inductor 生成不同的融合 kernel 与配置；quadruped 对应目标统计 kernel 可以编译通过。
这证明当前实际生成图存在任务相关的编译差异，不等同于“只要维数改成57就必定通过”。

`grad_to_wm=true` 时 `dreamer.py:_cal_grad()` 内调用 physics_head.training_loss()，使这段统计更新随世界模型进入编译图。`@torch.no_grad()` 仅控制求导，不会排除编译。此前 detached 模式是在编译函数外训练该decoder，因此未走这个融合路径。

## 后续修复方向与边界

建议仅让归一化统计更新走 eager，保留 float64 物理边界、原损失和 RSSM 梯度回传；需再做真实 CUDA 联合更新验证。此次仅诊断，未修改生产源码或重启任何训练。
此前CPU梯度验证证明了梯度可回传，但未覆盖当前任务的CUDA编译组合。
