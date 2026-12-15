"""T2-05 · 静默 Bug 变体 2：过滤分支在排序名次空间采样，忘记还原词表索引。

默认参数（top_k = 0 且 top_p = 1.0）走无过滤快速路径，采样结果与参考实现逐位一致；
一旦启用 Top-K 或 Top-P，代码就在 sorted_logits 上做 softmax 后直接 multinomial，
返回的是排序名次 rank 而不是真实 token_id —— 不报错、不告警，只是 token_id 系统性错误。

根因：过滤分支忘记 ``probs.scatter_(1, sorted_index, sorted_probs)``（或等价的
``sorted_index.gather(1, tokens)``），把排序空间的名次直接当成了词表索引返回。
"""

from __future__ import annotations

from typing import Optional

import torch


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Temperature + Top-K + Top-P (nucleus) 联合过滤后按词表分布采样。"""
    if logits.dim() != 2:
        raise ValueError(f"logits 必须是二维 [B, V]，实际 shape={tuple(logits.shape)}")
    vocab = int(logits.shape[-1])
    if vocab <= 0:
        raise ValueError("词表维度 V 必须为正数")

    temperature = float(temperature)
    if temperature < 0.0:
        raise ValueError("temperature 必须 >= 0")
    top_k = int(top_k)
    top_p = float(top_p)
    if not 0.0 <= top_p <= 1.0:
        raise ValueError("top_p 必须落在 [0.0, 1.0] 区间")

    if temperature == 0.0:
        return torch.argmax(logits, dim=-1).to(torch.int64)

    scaled = logits.to(torch.float32) / temperature

    # 需要过滤时才排序；无过滤时直接按原始词表顺序采样（快速路径）。
    if top_k > 0 or top_p < 1.0:
        sorted_logits, sorted_index = torch.sort(scaled, dim=-1, descending=True)

        if 0 < top_k < vocab:
            sorted_logits = sorted_logits.clone()
            sorted_logits[..., top_k:] = float("-inf")

        if top_p < 1.0:
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            keep = (cumulative - sorted_probs) <= top_p
            sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))

        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        tokens = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        # BUG: 忘记把排序名次映射回真实词表索引
        #      tokens = sorted_index.gather(1, tokens)
        return tokens.squeeze(1).to(torch.int64)

    probs = torch.softmax(scaled, dim=-1)
    tokens = torch.multinomial(probs, num_samples=1, generator=generator)
    return tokens.squeeze(1).to(torch.int64)
