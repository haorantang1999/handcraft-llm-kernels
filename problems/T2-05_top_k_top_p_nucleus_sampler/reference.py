"""T2-05 · 官方参考实现：Temperature + Top-K + Top-P (Nucleus) 联合过滤采样器。

设计要点（工业级）：
1. ``temperature == 0`` 必须在除法之前短路为逐行 argmax：否则 logits / 0 会产生
   ±inf，softmax 之后整行 NaN。
2. 温度缩放只作用于 logits（logits / T），绝不能先 softmax 再除以 T —— 后者破坏归一化。
3. 过滤统一在“按概率降序”的排序空间完成：一次 ``torch.sort`` 同时服务 Top-K 与
   Top-P，避免对 [B, V] 做多次全量扫描。
4. Top-P 采用“右移一位”的累计概率掩码 ``keep_i = (cumsum_i - p_i <= top_p)``：
   保证第一个跨越阈值的 token 被保留，并且天然至少保留 argmax（i=0 时左边累计为 0）。
5. 采样前必须把排序空间的概率 ``scatter_`` 回原始词表索引，``multinomial`` 返回的
   才是真实 token_id 而不是排名序号。
6. 全部过滤 / softmax / cumsum 在 float32 中完成，输入 dtype 只影响读取；输出统一 int64。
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

    # ① temperature = 0：确定性贪心，必须在除法前短路（logits / 0 -> inf/nan）
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1).to(torch.int64)

    # ② 温度缩放：对 logits 做除法，然后进入“按概率降序”的排序空间
    scaled = logits.to(torch.float32) / temperature
    sorted_logits, sorted_index = torch.sort(scaled, dim=-1, descending=True)

    # ③ Top-K：直接截断排序后的长尾；top_k >= V 或 top_k <= 0 时等价于关闭
    if 0 < top_k < vocab:
        sorted_logits = sorted_logits.clone()
        sorted_logits[..., top_k:] = float("-inf")

    # ④ Top-P：右移一位的累计概率掩码
    #    keep_i = (Σ_{j<i} p_j <= top_p)，其中 Σ_{j<i} p_j = cumsum_i - p_i
    if top_p < 1.0:
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumulative - sorted_probs) <= top_p
        sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))

    # ⑤ 在过滤后的集合上重新归一化，并把概率 scatter 回原始词表索引
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    probs = torch.zeros_like(sorted_probs)
    probs.scatter_(1, sorted_index, sorted_probs)

    # ⑥ 按真实词表分布采样；相同 generator 种子必须给出逐位一致的结果
    tokens = torch.multinomial(probs, num_samples=1, generator=generator)
    return tokens.squeeze(1).to(torch.int64)
