# 结论边界

- 恢复拒绝率是已记录的物理可靠性证据，不是已入 replay 的坏数据比例。被拒绝/未提交分支通过事务隔离；通过 guard 也不等于功能恢复正确。
- 所有 1120 配置是 detached physics decoder；当前启动器的梯度开关和评估模式已改变，不能混作同一批实验条件。
- 历史截断组未严格控制源码版本与随机数路径，CC adv-pos 还缺完整参考日志。组均值变化是描述性比较，非已确立重建因果效果或显著性结论。
- 只有 3 个 seeds；Hopper/Quadruped 方差很大，不能把所有设置统一描述成显著退化。
- 没有 held-out/imagined-feature 物理误差、恢复后功能误差和候选预测优势校准记录，decoder OOD/latent 不一致是有具体代码机制和拒绝记录支持的优先假设，尚未完成直接因果验证。
- normalized online train loss 不等于 raw physics RMSE；跨任务值不适合直接比较误差倍数。连续动作 entropy 可以为负。
- 关键已选 scalar 中未见 NaN/Inf，不代表所有可能的数值/梯度问题都被排除。
- 本次仅读事件和日志、生成分析产物，未执行新训练、checkpoint 推理、环境续跑或生产源码修改。
