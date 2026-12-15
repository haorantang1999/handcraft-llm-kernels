"""T2-03 · 静默 Bug 变体 2：对数比相减符号写反（ref - policy）。

隐式奖励方向整体反了：loss 变成"惩罚 chosen、奖励 rejected"。形状、dtype、有限性
全部合法，普通 smoke 只能看到 loss 数值略高/略低；但梯度方向是反的，
训练越久模型越倾向生成被标注为 rejected 的回答，偏好准确率会反向塌陷。

根因：``chosen_log_ratio = ref_chosen_logps - policy_chosen_logps``（rejected 同理）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # BUG: 对数比方向写反了（应为 policy - ref）。
    chosen_log_ratio = ref_chosen_logps.detach().to(torch.float32) - policy_chosen_logps.to(torch.float32)
    rejected_log_ratio = ref_rejected_logps.detach().to(torch.float32) - policy_rejected_logps.to(torch.float32)

    chosen_rewards = float(beta) * chosen_log_ratio
    rejected_rewards = float(beta) * rejected_log_ratio

    margin = chosen_log_ratio - rejected_log_ratio
    loss = -F.logsigmoid(float(beta) * margin).mean()
    return loss, chosen_rewards, rejected_rewards
