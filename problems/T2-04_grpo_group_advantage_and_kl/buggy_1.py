"""T2-04 · 静默 Bug 变体 1：优势均值/标准差跨整个 Batch 混合归一化。

把 rewards 直接当成一维向量在全部 B = num_prompts*group_size 个回答上求 mean/std，
然后才 reshape 回 [B, 1]。当所有 prompt 的奖励分布相同时（例如均匀数据或单组数据），
全局统计量恰好等于组内统计量，结果完全正确；但在真实训练里不同 prompt 的难度、
通过率差异巨大，全局归一化会把"简单 prompt 的好回答"和"困难 prompt 的好回答"
混到同一尺度上，组内相对比较（GRPO 的核心）被彻底破坏 —— 不报错、不 NaN。

根因：advantage 用的是 rewards.reshape(-1) 的全局 mean/std，而不是
reshape(num_prompts, group_size) 后在 dim=1 上求。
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
    batch_size, _seq_len = logps.shape
    group_size = int(group_size)

    current = logps.to(torch.float32)
    old = old_logps.detach().to(torch.float32)
    reference = ref_logps.detach().to(torch.float32)
    mask = response_mask.detach().to(torch.float32)

    # BUG: 在全部 B 个回答上混合求均值/标准差，而不是在 [num_prompts, group_size] 组内求。
    reward_flat = rewards.detach().to(torch.float32).reshape(-1)
    global_mean = reward_flat.mean()
    global_std = reward_flat.std(unbiased=False)
    advantage = (reward_flat - global_mean) / (global_std + 1e-4)
    advantage = torch.where(global_std > 1e-6, advantage, torch.zeros_like(advantage))
    advantage = advantage.reshape(batch_size, 1)

    log_ratio = current - old
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
    surrogate_unclipped = ratio * advantage
    surrogate_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.minimum(surrogate_unclipped, surrogate_clipped)

    token_count = mask.sum()
    if float(token_count.item()) <= 0.0:
        return current.sum() * 0.0

    pg_loss = -(surrogate * mask).sum() / token_count

    log_ref_ratio = torch.clamp(reference - current, min=-20.0, max=20.0)
    kl_per_token = torch.expm1(log_ref_ratio) - log_ref_ratio
    kl_loss = (kl_per_token * mask).sum() / token_count

    return pg_loss + float(kl_beta) * kl_loss
