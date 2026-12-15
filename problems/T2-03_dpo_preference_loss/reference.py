"""T2-03 · 官方参考实现：DPO 偏好对齐 Loss + 隐式奖励。

设计要点（工业级）：
1. 隐式奖励 r = beta · (log pi_theta - log pi_ref)，方向严格是 policy - ref；
   写反会让模型朝"劣化回答"方向优化，是 DPO 实现里最致命的符号事故。
2. ref_logps 一律 detach()：参考模型是冻结锚点，绝不能把梯度回传给它
   （真实训练里 ref 前向在 no_grad 下跑，这里显式 detach 保证语义不依赖调用方）。
3. loss 用 F.logsigmoid 而不是 -log(sigmoid(x))：后者在 x 极负时 sigmoid 下溢为 0，
   log(0) = -Inf，一步就能把 Adam 动量污染成 NaN。logsigmoid 内部走
   log(1+exp(-x)) 的稳定分支，x = -200 时返回约 -200。
4. 全部计算提升到 float32 后归约，输出标量 float32；
   rewards 保持与 policy 侧的计算图连接（用于日志 / 准确率统计 / 反向）。
5. 纯逐元素算子，天然支持非连续输入。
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
    """``loss = mean(-logsigmoid(beta·(Δchosen - Δrejected)))``，Δ = policy - ref。"""
    if policy_chosen_logps.shape != policy_rejected_logps.shape:
        raise ValueError("policy_chosen_logps / policy_rejected_logps shapes must match")
    if ref_chosen_logps.shape != ref_rejected_logps.shape:
        raise ValueError("ref_chosen_logps / ref_rejected_logps shapes must match")
    if policy_chosen_logps.shape != ref_chosen_logps.shape:
        raise ValueError("policy / reference logps shapes must match")

    # ---- 1) 隐式奖励：r = beta · (log pi_theta - log pi_ref) -------------
    # ref 侧必须 detach：参考模型是冻结锚点，梯度只能回到 policy。
    chosen_log_ratio = policy_chosen_logps.to(torch.float32) - ref_chosen_logps.detach().to(torch.float32)
    rejected_log_ratio = policy_rejected_logps.to(torch.float32) - ref_rejected_logps.detach().to(torch.float32)

    chosen_rewards = float(beta) * chosen_log_ratio
    rejected_rewards = float(beta) * rejected_log_ratio

    # ---- 2) Bradley-Terry 偏好似然的负对数 ------------------------------
    margin = chosen_log_ratio - rejected_log_ratio
    # -logsigmoid(x) = softplus(-x)：x -> -inf 时约等于 -x，永远有限。
    loss = -F.logsigmoid(float(beta) * margin).mean()
    return loss, chosen_rewards, rejected_rewards
