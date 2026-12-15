"""T3-04 · 静默 Bug 变体 1：拒绝后从原始 p_target 重采样，漏掉残差分布修正。

可以正常 import、无异常跑完；接受判定、截断逻辑、bonus token 全部正确，
常规"全部接受"路径与参考实现逐 token 一致，只有"发生拒绝"时会静默偏移。

根因：首次拒绝分支里直接
    torch.multinomial(target_probs[step], num_samples=1, generator=generator)
而不是从
    normalize(clamp_min(target_probs[step] - draft_probs[step], 0))
归一化后的修正残差分布重采样。这破坏了无损采样定理：
P(输出=t) 不再等于 p_target[t]，而是变成被 draft 折减后再用 p_target 重复补偿的分布，
重采样出的 token 甚至可能落在残差概率为 0 的 token 上。
"""

from __future__ import annotations

import torch


def _as_float_tensor(name: str, value: torch.Tensor, ndim: int) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} 必须是 torch.Tensor，收到 {type(value).__name__}")
    if value.dim() != ndim:
        raise ValueError(f"{name} 必须是 {ndim} 维张量，收到 shape={tuple(value.shape)}")
    return value.detach().to(torch.float32)


def speculative_verify_step(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    uniform_rands: torch.Tensor,
    generator: torch.Generator | None = None,
) -> list[int]:
    if not isinstance(draft_tokens, torch.Tensor):
        raise TypeError(f"draft_tokens 必须是 torch.Tensor，收到 {type(draft_tokens).__name__}")
    if draft_tokens.dim() != 1:
        raise ValueError(f"draft_tokens 必须是一维 [K]，收到 shape={tuple(draft_tokens.shape)}")

    draft_probs = _as_float_tensor("draft_probs", draft_probs, 2)
    target_probs = _as_float_tensor("target_probs", target_probs, 2)
    uniform_rands = _as_float_tensor("uniform_rands", uniform_rands, 1)

    k_steps = int(draft_tokens.numel())
    vocab_size = int(draft_probs.shape[1])
    if tuple(draft_probs.shape) != (k_steps, vocab_size):
        raise ValueError(
            f"draft_probs shape 应为 {(k_steps, vocab_size)}，收到 {tuple(draft_probs.shape)}"
        )
    if tuple(target_probs.shape) != (k_steps + 1, vocab_size):
        raise ValueError(
            f"target_probs shape 应为 {(k_steps + 1, vocab_size)}（[K+1, V]，第 K 行给 bonus token），"
            f"收到 {tuple(target_probs.shape)}"
        )
    if tuple(uniform_rands.shape) != (k_steps,):
        raise ValueError(f"uniform_rands shape 应为 {(k_steps,)}，收到 {tuple(uniform_rands.shape)}")

    draft_token_list = [int(token) for token in draft_tokens.detach().to(torch.long).tolist()]
    output: list[int] = []

    for step in range(k_steps):
        token = draft_token_list[step]
        p_draft_token = float(draft_probs[step, token])
        p_target_token = float(target_probs[step, token])

        if p_draft_token > 0.0:
            accept_prob = min(1.0, p_target_token / p_draft_token)
        else:
            accept_prob = 1.0

        if float(uniform_rands[step]) < accept_prob:
            output.append(token)
            continue

        # BUG: 拒绝后直接从大模型原始分布 p_target 重采样，
        # 没有先减去草稿概率、也没有归一化残差 max(0, p_target - p_draft)。
        sampled = torch.multinomial(target_probs[step], num_samples=1, generator=generator)
        output.append(int(sampled.item()))
        return output

    bonus = torch.multinomial(target_probs[k_steps], num_samples=1, generator=generator)
    output.append(int(bonus.item()))
    return output
