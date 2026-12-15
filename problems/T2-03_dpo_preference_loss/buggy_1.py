"""T2-03 · 静默 Bug 变体 1：手写 -log(sigmoid(x))，极端负 margin 下损失下溢为 Inf。

margin 正常的常规数据上结果与参考实现一致到 1e-7；但当 ``beta * margin`` 非常负
（困难偏好对 / 训练后期），fp32 的 ``sigmoid(-200)`` 下溢为精确 0.0，
``log(0) = -Inf`` → loss 变 +Inf，反向传播时 -1/s = -Inf 乘 s'(x)=0 得到 NaN 梯度。
一个 Inf 就能污染整个 batch 的 mean 与后续 Adam 动量。

根因：``-torch.log(torch.sigmoid(...))`` 而不是数值稳定的 ``-logsigmoid(...)``。
"""

from __future__ import annotations

import torch


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen_log_ratio = policy_chosen_logps.to(torch.float32) - ref_chosen_logps.detach().to(torch.float32)
    rejected_log_ratio = policy_rejected_logps.to(torch.float32) - ref_rejected_logps.detach().to(torch.float32)

    chosen_rewards = float(beta) * chosen_log_ratio
    rejected_rewards = float(beta) * rejected_log_ratio

    margin = chosen_log_ratio - rejected_log_ratio
    # BUG: 先 sigmoid 再 log —— 大负值时 sigmoid 下溢为 0，log(0) = -Inf。
    loss = -torch.log(torch.sigmoid(float(beta) * margin)).mean()
    return loss, chosen_rewards, rejected_rewards
