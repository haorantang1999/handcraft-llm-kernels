"""T3-01 · 官方参考实现：单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型。

设计要点（工业级）：
1. 全程只切片 K/V 的第 t 块（[B, H, block_size, D]），每块产生 [B, H, S, block_size]
   的分数块；**永远不物化 [S, S]** —— 这正是 FlashAttention 把 HBM 读写从 O(S²) 降到
   O(S·D) 的核心。
2. 在线 softmax：维护 running_max m、running_sum l 与输出累加器 O；当块内出现更大的
   分数时，用 α = exp(m_old - m_new) 把历史 O 与 l 换到新基准后再累加当前块。
3. 初始化 m = -inf、l = 0、O = 0：第一块 α = exp(-inf - 有限值) = 0，历史项自然清零，
   不需要特判“是不是第一块”。
4. 统计量/累加器一律在 float32 中计算，最后 cast 回输入 dtype，兼顾 fp16/bf16 数值稳定。
5. 不依赖输入连续性：所有算子都按逻辑形状工作，切片对非连续 view 同样合法。
6. S 不能被 block_size 整除时，最后一块用 min(start + block_size, S) 按实际长度切片，
   不补零、不做任何额外掩码 —— 少加载的 K/V 本来就不该出现在 softmax 里。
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
        raise ValueError(
            f"q/k/v shape 必须一致，实际 q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    block_size = int(block_size)
    if block_size < 1:
        raise ValueError("block_size 必须 >= 1")
    batch, heads, seq, dim = (int(s) for s in q.shape)
    if seq < 1 or dim < 1:
        raise ValueError("S 与 D 必须为正数")

    dtype = q.dtype
    # 统一升到 float32 计算：fp16 的 exp/累加会丢精度甚至溢出，bf16 尾数太短
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    v32 = v.to(torch.float32)
    scale = 1.0 / math.sqrt(float(dim))

    # 在线 softmax 的三个累加器（[B, H, S] / [B, H, S, D]），显存 O(S·D)
    out = torch.zeros((batch, heads, seq, dim), dtype=torch.float32)
    running_max = torch.full((batch, heads, seq), float("-inf"), dtype=torch.float32)
    running_sum = torch.zeros((batch, heads, seq), dtype=torch.float32)

    for start in range(0, seq, block_size):
        end = min(start + block_size, seq)  # 最后一块允许短于 block_size
        k_block = k32[..., start:end, :]  # [B, H, block_len, D]
        v_block = v32[..., start:end, :]

        # ① 当前块的分数 [B, H, S, block_len]：这是允许的最大中间量，绝不是 [S, S]
        scores = torch.matmul(q32 * scale, k_block.transpose(-1, -2))

        # ② 更新 running_max：块内最大值与历史最大值取 max
        block_max = scores.max(dim=-1).values
        new_max = torch.maximum(running_max, block_max)

        # ③ 在线重缩放：把历史累加器从旧基准 m_old 换到新基准 m_new
        alpha = torch.exp(running_max - new_max)  # 第一块 exp(-inf - 有限值) = 0
        scores = torch.exp(scores - new_max.unsqueeze(-1))
        running_sum = running_sum * alpha + scores.sum(dim=-1)
        out = out * alpha.unsqueeze(-1) + torch.matmul(scores, v_block)
        running_max = new_max

    # ④ 最后一步才做全局归一化：O_i = (未归一化加权和) / l_i
    out = out / running_sum.unsqueeze(-1)
    return out.to(dtype)
