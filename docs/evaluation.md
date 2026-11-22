# 训练评估时机

`trainer.eval_at_last` 控制评估环境的创建时间与评估时机，基础配置默认为 `false`。

- `false`：保留原有行为，启动时按 `env.eval_episode_num` 创建评估环境，训练期间按
  `trainer.eval_every` 和 `trainer.eval_episode_num` 进行周期评估；不追加结束评估。
- `true`：启动时只创建采集环境，训练期间不创建或运行评估环境。正常训练完成并保存
  `latest.pt` 后，关闭采集环境，再创建 10 个评估环境，各统计第一个完整 episode，随后关闭。
  此模式固定评估 10 个 episode，即使 `env.eval_episode_num=0` 也会进行结束评估。

```bash
python train.py env=dmc_proprio trainer.eval_at_last=true
python train.py env=dmc_proprio trainer.eval_at_last=false
```

`uv_run.sh` 顶部提供 `eval_at_last=true`；`run.sh` 也提供该开关，保留周期评估默认值 `false`。
开关会写入 tmux worker，并通过 `trainer.eval_at_last` 传入 Hydra。

最终评估的统计对象是每个 episode 的累计回报，策略沿用原有 `eval=True` 模式。
对 10 个回报计算算术平均值和总体方差（除以 10，`ddof=0`）。结果写入
`metrics.jsonl` 和 TensorBoard：

| 指标 | 含义 |
| --- | --- |
| `episode/eval_score` | 10 个 episode 的平均累计回报 |
| `episode/eval_score_variance` | 10 个累计回报的总体方差 |
| `episode/eval_episodes` | 评估 episode 数，固定为 10 |

`console.log` 同时保留六位小数的汇总，例如：

```text
Final evaluation (10 episodes): return mean=5.500000, variance=8.250000
```

最终评估不会增加 replay 或执行模型更新。训练异常退出时不执行最终评估。
IsaacLab 尚不支持独立评估环境，启用此开关会在创建训练环境前报错。
