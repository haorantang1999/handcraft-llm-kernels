"""T3-01 · 静默 Bug 变体 2：循环结束后忘记把输出累加器除以全局归一化分母 l。

m 与 l 的在线更新、α 重缩放全部正确，唯一的缺陷是最后直接返回未归一化的加权和
``out`` 而不是 ``out / l``。S=1 时 l = exp(0) = 1，单 Token Decode 用例恰好完全正确；
其余长度下输出整体被放大约 l 倍。不报错、不告警。

根因：缺少在线 softmax 的最后一步 ``O_i = O_i / l_i``。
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
        out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)
        running_max = new_max

    # BUG: 忘记除以最终全局归一化分母 running_sum（S=1 时 running_sum 恰为 1，掩盖了问题）
    return out.to(dtype)
