# 物理 decoder 梯度开关核对

`physics_decoder_grad_to_wm=true` 设置正确，物理 decoder loss 会反传到 RSSM 和 encoder。

- 原样执行 worker 参数序列化，确认写入 `physics_decoder_grad_to_wm=true`。
- 提取实际 `train_job()`，以参数记录函数代替 Python；未执行启动器或 tmux。
- 最初发现未定义的 `trainer.eval_at_last` 导致 Hydra 报错。已按用户要求删除 uv_run.sh 中该参数的设置、校验、日志及传参。
- 删除后原样解析全部36条启动命令，全部通过；物理 decoder、梯度回传与重建均开启，物理 loss_scale=1。
- CPU 微型模型关闭其他 loss；false 时 RSSM 和 encoder 梯度均为0、参数不变，true 时两者梯度均非0且参数更新。
- 2项既有梯度开关与训练更新回归全部通过；本次脚本删除不涉及模型源码，模型源码哈希已再次核对一致。

开关控制在线物理 decoder 的监督 loss。原生观测 decoder 在 `rep_loss=dreamer` 下原本参与世界模型训练。梯度通过 replay posterior feature 回到 RSSM 和 encoder；物理 head 与主模型由各自优化器更新。

仅修改 uv_run.sh 删除评估参数，未改动算法代码、未启动正式训练。明细与源码哈希见 `status.json`。
