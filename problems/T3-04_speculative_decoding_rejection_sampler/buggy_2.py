"""T3-04 · 静默 Bug 变体 2：K 个草稿全部被接受时忘记追加 Bonus Token。

可以正常 import、无异常跑完；接受/拒绝判定与残差重采样逻辑与参考实现完全一致，
所有"发生拒绝"的路径输出都正确，唯独"全部接受"这条主路径静默少产出一个 Token。

根因：for 循环结束后直接 ``return output``，漏掉了
    output.append(torch.multinomial(target_probs[K], 1, generator=generator))
即没有利用大模型在第 K+1 个位置"白送"的那一次并行前向结果。
返回的 list 长度变成 K 而不是 K+1，属于结构性契约错误，但函数本身不抛异常。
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

        residual = torch.clamp(target_probs[step] - draft_probs[step], min=0.0)
        residual_sum = float(residual.sum())
        if residual_sum <= 0.0:
            residual = target_probs[step]
            residual_sum = float(residual.sum())
        probabilities = residual / residual_sum
        sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
        output.append(int(sampled.item()))
        return output

    # BUG: K 个草稿全部被接受时直接返回，漏掉从 target_probs[K] 采样的 bonus token。
    return output
