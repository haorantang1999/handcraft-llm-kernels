"""T3-01 · 静默 Bug 变体 1：在线更新时忘记对旧输出累加器乘修正系数 α。

单块路径（S <= block_size）下循环只跑一次，α 不参与历史累加，所以结果与参考实现
完全一致；只有序列被切成 2 块以上时，之前块在旧最大值基准下累加的输出没有乘
α = exp(m_old - m_new) 换到新基准，而分母 l 仍然按 α 正确更新 —— 分子分母基准不一致，
输出静默偏大。不报错、不告警。

根因：``out = out + P_t @ V_t`` 漏掉了 ``out * alpha`` 这一项（正确的在线重缩放）。
"""

from __future__ import annotations

import math

import torch


def tiled_flash_attention_proto(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """分块 + 在线 softmax 计算全注意力输出（禁止物化 [S, S] 矩阵）。"""
    if q.dim() != 4:
        raise ValueError(f"q 必须是四维 [B, H, S, D]，实际 shape={tuple(q.shape)}")
    if tuple(q.shape) != tuple(k.shape) or tuple(q.shape) != tuple(v.shape):
        raise ValueError("q/k/v shape 必须一致")
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size 必须 >= 1")
    batch, heads, seq, dim = (int(s) for s in q.shape)
    if seq < 1 or dim < 1:
        raise ValueError("S 与 D 必须为正数")

    dtype = q.dtype
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    v32 = v.to(torch.float32)
    scale = 1.0 / math.sqrt(float(dim))

    out = torch.zeros((batch, heads, seq, dim), dtype=torch.float32)
    running_max = torch.full((batch, heads, seq), float("-inf"), dtype=torch.float32)
    running_sum = torch.zeros((batch, heads, seq), dtype=torch.float32)

    for start in range(0, seq, block_size):
        end = min(start + block_size, seq)
        k_block = k32[..., start:end, :]
        v_block = v32[..., start:end, :]

        scores = torch.matmul(q32 * scale, k_block.transpose(-1, -2))
        block_max = scores.max(dim=-1).values
        new_max = torch.maximum(running_max, block_max)

        alpha = torch.exp(running_max - new_max)
        scores = torch.exp(scores - new_max.unsqueeze(-1))
        running_sum = running_sum * alpha + scores.sum(dim=-1)
        # BUG: 历史输出累加器没有乘 alpha 换到新的最大值基准
        out = out + torch.matmul(scores, v_block)
        running_max = new_max

    out = out / running_sum.unsqueeze(-1)
    return out.to(dtype)
