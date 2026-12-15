"""T2-03 · Direct Preference Optimization (DPO) 偏好对齐 Loss —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入（四个 shape 必须完全一致，通常为 [N] 的序列对数概率）：
        policy_chosen_logps   : log pi_theta(y_w | x)
        policy_rejected_logps : log pi_theta(y_l | x)
        ref_chosen_logps      : log pi_ref(y_w | x)   <- 冻结参考模型，不得携带梯度
        ref_rejected_logps    : log pi_ref(y_l | x)
        beta                  : Python float，默认 0.1
    输出（tuple，顺序固定）：
        loss             : 标量 0-dim Tensor，float32
        chosen_rewards   : shape 与输入一致，float32
        rejected_rewards : shape 与输入一致，float32

数学契约
--------
    chosen_log_ratio   = policy_chosen   - ref_chosen        # 方向必须是 policy - ref
    rejected_log_ratio = policy_rejected - ref_rejected
    chosen_reward      = beta * chosen_log_ratio
    rejected_reward    = beta * rejected_log_ratio
    margin             = chosen_log_ratio - rejected_log_ratio
    loss               = mean( -logsigmoid(beta * margin) )   # 数值稳定，禁止手写 -log(sigmoid())

要求
----
1. 禁止 import / 调用 trl（及其等价 DPO 封装），必须手写。
2. 必须使用 F.logsigmoid 或数学等价的数值稳定写法：极端负 margin
   （beta*margin = -200）时 loss 必须有限（约 200），绝不能出现 Inf / NaN。
3. ref_logps 必须 detach() 后再参与计算；loss 与 rewards 只对 policy 侧保留梯度。
4. 返回顺序严格为 (loss, chosen_rewards, rejected_rewards)。
5. policy == ref 时 loss 必须等于 ln 2 ≈ 0.6931。
6. 支持非连续（slice 后）1-D 输入张量，返回 dtype 统一为 float32。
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
    """返回 (loss, chosen_rewards, rejected_rewards)。

    loss 是对 batch 求平均的 -logsigmoid(beta * ((policy_chosen - ref_chosen)
    - (policy_rejected - ref_rejected)))；rewards 是 beta 缩放后的隐式奖励。
    """
    raise NotImplementedError("T2-03: 请手写 compute_dpo_loss")
