"""T2-05 · 静默 Bug 变体 1：Top-P 累积概率掩码没有右移一位。

代码可以正常 import、可以在默认参数（top_p = 1.0）下跑出与参考实现完全一致的
采样结果；只有启用 nucleus 过滤（0 < top_p < 1）时，第一个让累计概率跨过 top_p
的边界 token 会被错误 mask 成 -inf —— 不报错、不告警，只是 nucleus 少了一个 token。

根因：``keep = cumulative <= top_p`` 直接拿包含自身的累计概率比较；正确写法是
``keep = (cumulative - sorted_probs) <= top_p``（等价于把掩码右移一位）。
``keep[..., 0] = True`` 只是防止整行 -inf 的防御，并没有修复语义。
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
    sorted_logits, sorted_index = torch.sort(scaled, dim=-1, descending=True)

    if 0 < top_k < vocab:
        sorted_logits = sorted_logits.clone()
        sorted_logits[..., top_k:] = float("-inf")

    if top_p < 1.0:
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # BUG: 未右移一位 —— 边界 token 自身的累计概率也参与比较，第一个跨过
        #      top_p 的 token 被误杀。
        keep = cumulative <= top_p
        # 防御：至少保留概率最大的 token，避免整行 -inf 产生 NaN。
        keep[..., 0] = True
        sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))

    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    probs = torch.zeros_like(sorted_probs)
    probs.scatter_(1, sorted_index, sorted_probs)

    tokens = torch.multinomial(probs, num_samples=1, generator=generator)
    return tokens.squeeze(1).to(torch.int64)
