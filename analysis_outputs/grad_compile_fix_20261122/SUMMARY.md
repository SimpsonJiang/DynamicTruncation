# 归一化统计更新禁止编译（2026-11-22）

已在 `reconstruction/decoder.py:OnlinePhysicsDecoder.update_statistics()` 添加 `@torch.compiler.disable`。
生产模块只新增该装饰器与两行解释性注释；将这三行移除后，与 HEAD 原文件逐字一致。
统计公式、EMA更新顺序、有效行处理、float64精度、优化器及RSSM梯度路径均保留。

## 验证

- 10项针对性CPU回归通过；全仓库204项CPU测试通过，80.126秒。
- 新回归覆盖周期角/四元数、空/单行/部分/完整有效mask，比较编译训练与eager参考的loss、输入梯度、参数梯度及全部状态，逐位一致；每个有效batch统计更新一次，跨mask不重复编译。
- GPU6串行检查finger_spin、hopper_hop、quadruped_run三个真实MuJoCo schema，使用合成输入和未训练模型。
- 物理decoder使用生产尺寸 `[1024,2560]` 输入、hidden=256，编码目标维数7/15/57，各连续3次CUDA编译forward/backward和Float64Adam更新通过。loss、梯度与eager参考在设定误差内一致，统计buffer逐位一致。
- 微型Dreamer每个schema连续3次 `torch.compile(mode="reduce-overhead")` + AMP联合更新通过；CQ critic、symlog Wasserstein、positive_only截断、候选生成开启，第三次包含分支根。
- 将其他loss权重全部置0后，RSSM、encoder与物理head梯度均非0，RSSM参数确实更新；EMA每次仅更新一次。
- Black、isort、Flake8和git diff --check通过。详细数值见 `cuda/results.json`，验证范围与源码哈希见 `status.json`。

## 范围

CUDA联合检查的世界模型为B=2、T=4、H=3、deter=32、stoch=4×4、物理head hidden=16，AMP初始scale设为1。
物理decoder独立检查覆盖生产形状，但没有重跑完整12M、B=16、T=64、H=15的正式训练，未测量长期吞吐或训练质量。
只读取DMC任务schema，未执行环境轨迹或恢复分支；联合检查中的branch root是合成测试输入。
没有修改启动器、重启已有训练或自动重跑失败实验。修改供新启动进程使用。

复现命令（先选定空闲GPU并设置独立缓存、CPU/编译线程限制）：

```bash
PYTHONPATH=.:tests .venv/bin/python tests/smoke_physics_statistics_compile.py --device cuda:0 --output <output_directory>
```
