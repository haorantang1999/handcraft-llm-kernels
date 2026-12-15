"""T2-04 · GRPO 组内相对优势与无偏 Schulman KL 惩罚 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入：
        logps         : [B, T]  当前策略逐 token 的对数概率（requires_grad 叶子）
        old_logps     : [B, T]  采样时旧策略的对数概率（必须 detach）
        ref_logps     : [B, T]  冻结参考模型的对数概率（必须 detach）
        rewards       : [B]     每个回答的终局标量奖励；B = num_prompts * group_size，
                                按 [num_prompts, group_size] 行优先展平排列
        response_mask : [B, T]  1 = 真实 response token，0 = padding（逐 token 生效）
        group_size    : int     G，必须整除 B
        clip_eps      : float   PPO clip 半径，默认 0.2
        kl_beta       : float   KL 惩罚系数，默认 0.04
    输出：
        loss          : 标量 0-dim Tensor，float32

数学契约
--------
    1) 组内优势（先把 rewards reshape 成 [num_prompts, group_size]）：
           mean_g = mean(组内奖励)，std_g = std(组内奖励, unbiased=False)
           A[g, i] = (r[g, i] - mean_g) / (std_g + 1e-4)；std_g ≈ 0 时 A = 0
    2) PPO 重要性采样比与 clip：
           ratio_t = exp(logps_t - old_logps_t)
           L_pg = -( Σ_t mask_t · min(ratio_t·A, clip(ratio_t, 1-eps, 1+eps)·A) ) / Σ_t mask_t
    3) 无偏 Schulman KL（k1，恒 >= 0）：
           KL_t = exp(ref_logps_t - logps_t) - (ref_logps_t - logps_t) - 1
           L_kl = ( Σ_t mask_t · KL_t ) / Σ_t mask_t
    4) L = L_pg + kl_beta · L_kl

要求
----
1. 禁止调用任何现成的 RL / PPO / GRPO 封装库；禁止跨整个 batch 混合归一化奖励，
   必须 reshape 成 [num_prompts, group_size] 在组内独立求 mean/std。
2. 组内 std ≈ 0（奖励全部相同，或 group_size=1）时优势必须安全归零，绝不产生 NaN。
3. response_mask 必须逐 token 参与 pg 与 KL 的加权和与分母，padding 位置不得污染结果。
4. KL 必须使用 Schulman 估计器 exp(ref-cur) - (ref-cur) - 1（不是 log ratio 的平方）。
5. old_logps / ref_logps / rewards / response_mask 都必须 detach，梯度只回传到 logps。
6. ratio 超出 [1-clip_eps, 1+clip_eps] 时必须按 PPO 语义裁剪。
7. 返回标量 float32；全部 mask 为 0 时返回 0.0。
"""

from __future__ import annotations

import torch


def compute_grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    rewards: torch.Tensor,
    response_mask: torch.Tensor,
    group_size: int,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    """返回 GRPO 的 (policy-gradient + kl_beta * KL) 标量损失。"""
    raise NotImplementedError("T2-04: 请手写 compute_grpo_loss")
