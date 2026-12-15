"""T2-04 · 官方参考实现：GRPO 组内相对优势 + PPO clip + 无偏 Schulman KL。

设计要点（工业级）：
1. 优势必须在"组内"归一化：先把 rewards reshape 成 [num_prompts, group_size]，
   再在 dim=1 上求 mean / std(unbiased=False)。跨 batch 混合归一化会把不同难度
   prompt 的奖励尺度混在一起，彻底破坏 GRPO 的组内相对比较语义。
2. std ≈ 0（奖励全相同，或 group_size=1）时优势显式置 0：
   用 where(std > 1e-6, ...) 而不是裸除，既避免 0 除，也顺带免疫
   group_size=1 时 unbiased std 为 NaN 的陷阱。
3. PPO 目标用 min(ratio·A, clip(ratio)·A)：A > 0 时防止 ratio 涨过 1+eps，
   A < 0 时防止 ratio 跌穿 1-eps；对 log_ratio 做 clamp 只为防 exp 溢出（clip 语义不变）。
4. KL 用 Schulman k1 估计 exp(ref-cur) - (ref-cur) - 1 = expm1(x) - x，
   逐 token 计算、恒 >= 0、期望无偏；不用 log-ratio 平方（k2 方差更大且非无偏）。
5. response_mask 逐 token 加权，分母是 mask.sum() 而不是 B*T；
   全 0 mask 时返回与计算图相连的 0.0。
6. old / ref / rewards / mask 全部 detach：梯度只回传到当前策略 logps。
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
    """``L = L_pg + kl_beta · L_kl``，逐 token 用 response_mask 加权。"""
    if logps.dim() != 2:
        raise ValueError(f"logps must be [B, T], got shape {tuple(logps.shape)}")
    if old_logps.shape != logps.shape or ref_logps.shape != logps.shape:
        raise ValueError("old_logps / ref_logps must have the same shape as logps")
    if response_mask.shape != logps.shape:
        raise ValueError("response_mask must have the same shape as logps")

    batch_size, _seq_len = logps.shape
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if batch_size % group_size != 0:
        raise ValueError(f"B={batch_size} must be divisible by group_size={group_size}")

    current = logps.to(torch.float32)
    old = old_logps.detach().to(torch.float32)
    reference = ref_logps.detach().to(torch.float32)
    mask = response_mask.detach().to(torch.float32)

    # ---- 1) 组内相对优势 ------------------------------------------------
    num_prompts = batch_size // group_size
    reward_group = rewards.detach().to(torch.float32).reshape(num_prompts, group_size)
    group_mean = reward_group.mean(dim=1, keepdim=True)
    # unbiased=False：group_size=1 时 std=0 而不是 NaN
    group_std = reward_group.std(dim=1, keepdim=True, unbiased=False)
    advantage = (reward_group - group_mean) / (group_std + 1e-4)
    # std ≈ 0 的组没有任何相对信息可学，显式归零（也避免除零/NaN）
    advantage = torch.where(group_std > 1e-6, advantage, torch.zeros_like(advantage))
    advantage = advantage.reshape(batch_size, 1)

    # ---- 2) PPO ratio + clip -------------------------------------------
    log_ratio = current - old
    # clamp 只为防 exp 溢出；超过 ±20 的 ratio 早已在 clip 区间之外，语义不变。
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
    surrogate_unclipped = ratio * advantage
    surrogate_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.minimum(surrogate_unclipped, surrogate_clipped)

    token_count = mask.sum()
    if float(token_count.item()) <= 0.0:
        # 没有任何真实 response token：返回与计算图相连的 0.0。
        return current.sum() * 0.0

    pg_loss = -(surrogate * mask).sum() / token_count

    # ---- 3) 无偏 Schulman KL 估计 --------------------------------------
    log_ref_ratio = torch.clamp(reference - current, min=-20.0, max=20.0)
    kl_per_token = torch.expm1(log_ref_ratio) - log_ref_ratio
    kl_loss = (kl_per_token * mask).sum() / token_count

    return pg_loss + float(kl_beta) * kl_loss
