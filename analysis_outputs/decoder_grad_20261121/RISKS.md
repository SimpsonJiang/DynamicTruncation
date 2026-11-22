# 验证范围

- 当前36条实际启动命令已全部通过 Hydra 配置解析；原 eval_at_last 配置错误已通过删除该超参数消除。
- 本次为启动参数模拟、Hydra 配置解析和小型 CPU 梯度验证，没有启动正式训练。
- CPU 验证不等同于 CUDA、AMP 和完整 torch.compile 训练验证；正式 launcher 保持 model.compile=True。
- 修改启动脚本只影响重新生成的 worker 和新进程；已启动的 worker/训练使用启动时保存的参数。
- 不包含重建质量、回报表现或启用梯度后的训练耗时评估。
