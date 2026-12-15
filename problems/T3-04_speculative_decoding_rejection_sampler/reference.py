"""T3-04 · 官方参考实现：投机采样（Speculative Decoding）无损接受/拒绝判定与残差重采样。

契约（与 starter.py 完全一致）::

    draft_tokens:  [K]        int64，draft 模型猜出的 K 个 token id
    draft_probs:   [K, V]     草稿模型在每个位置上的 next-token 分布（行和为 1）
    target_probs:  [K+1, V]   大模型分布：前 K 行对应草稿的 K 个位置，
                              最后一行 target_probs[K] 是第 K+1 个位置（bonus token）的分布
    uniform_rands: [K]        ∈ [0, 1)，接受判定随机数（显式传入 -> 判题可复现）
    generator:     Optional[torch.Generator]，残差重采样 / bonus 采样的 RNG

算法（Leviathan et al. 2023 / Chen et al. 2023 的标准 rejective sampling）::

    for i in 0..K-1:
        a_i = min(1, p_target[i, x_i] / p_draft[i, x_i])
        if u_i < a_i:                 # 接受：直接采用草稿 token
            output.append(x_i); continue
        # 首次拒绝：从修正残差分布采样替换该位置，并截断后续草稿
        p_res = normalize(clamp_min(p_target[i] - p_draft[i], 0))
        output.append(sample(p_res))
        return output
    # K 个草稿全部接受：从 target_probs[K] 额外采 1 个 bonus token
    output.append(sample(target_probs[K]))
    return output

为什么无损：每个位置输出 token 的边缘分布恰好等于 target 分布

    P(输出 = t) = min(p_draft[t], p_target[t])
                + (1 - Σ_j min(p_draft[j], p_target[j])) · p_res[t]
                = min(p_draft[t], p_target[t]) + max(0, p_target[t] - p_draft[t])
                = p_target[t]

因此整条序列的分布与直接用大模型自回归解码严格逐 token 一致（无损加速）。

工程细节：
1. probs 统一升到 float32 后再做减法/归一化，避免低精度下残差被舍入成 0。
2. draft 概率为 0 的位置（理论上不会出现）按"必接受"处理，等价于 min(1, +inf)。
3. 残差和为 0（数学上不可能发生，只可能是数值退化）时回退到 target 分布，
   保证函数永远返回合法 token，不抛异常、不产生 NaN。
4. 采样一律走 ``torch.multinomial(..., generator=generator)``，保证同 seed 同结果。
"""

from __future__ import annotations

import torch


def _as_float_tensor(name: str, value: torch.Tensor, ndim: int) -> torch.Tensor:
    """校验并转成 float32 视图（detach 掉不需要的梯度）。"""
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
    """执行投机解码的单步 verify，返回本步最终接受的 token 列表。"""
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
            f"draft_probs shape 应为 {(k_steps, vocab_size)}（K 来自 draft_tokens），"
            f"收到 {tuple(draft_probs.shape)}"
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

        # a_i = min(1, p_target / p_draft)；draft 概率为 0 时视为必接受（不可能被拒绝）。
        if p_draft_token > 0.0:
            accept_prob = min(1.0, p_target_token / p_draft_token)
        else:
            accept_prob = 1.0

        if float(uniform_rands[step]) < accept_prob:
            output.append(token)
            continue

        # ---- 首次拒绝：残差分布 normalize(clamp_min(p_target - p_draft, 0)) ----
        residual = torch.clamp(target_probs[step] - draft_probs[step], min=0.0)
        residual_sum = float(residual.sum())
        if residual_sum <= 0.0:
            # 数值退化兜底（真实采样中拒绝概率为 0 时不会走到这里）。
            residual = target_probs[step]
            residual_sum = float(residual.sum())
        probabilities = residual / residual_sum
        sampled = torch.multinomial(probabilities, num_samples=1, generator=generator)
        output.append(int(sampled.item()))
        return output

    # ---- K 个草稿全部接受：从大模型第 K+1 个位置额外采 1 个 bonus token ----
    bonus = torch.multinomial(target_probs[k_steps], num_samples=1, generator=generator)
    output.append(int(bonus.item()))
    return output
