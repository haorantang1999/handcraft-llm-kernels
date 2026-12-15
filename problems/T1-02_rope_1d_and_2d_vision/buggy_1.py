"""T1-02 · 静默 Bug 变体 1：H/W 频率直接相加，没有切成两个独立旋转的子空间。

代码可以正常 import、可以无异常跑完前向，形状/dtype 全部合法；在
grid_hw=(1, 1)（位置角全为 0）时甚至与参考实现逐位一致。但只要网格里
存在非零的 h 或 w，两个空间轴的相位就会互相污染。

根因：先 ``combined = pos_h + pos_w``，再用整张频率表对**整个 head_dim**
做标准 1D rotate_half 旋转。数学上等价于把二维位置折叠成一维的 h + w，
于是 (h=1, w=0) 与 (h=0, w=1) 得到完全相同的旋转角 —— 行/列方向不再可区分。
"""

from __future__ import annotations

import torch


def _freq_table(head_dim: int, base: float) -> torch.Tensor:
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)
    return 1.0 / torch.pow(torch.tensor(float(base), dtype=torch.float32), exponent)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope_additive(
    t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    dtype = t.dtype
    t32 = t.to(torch.float32)
    # BUG: 把 H 与 W 两个坐标直接相加成一个标量相位，再旋转整个 head_dim。
    combined = pos_h + pos_w                                          # [S]
    angles = combined.unsqueeze(-1) * inv_freq.unsqueeze(0)           # [S, D/2]
    cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)   # [S, D]
    sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (t32 * cos + _rotate_half(t32) * sin).to(dtype)


def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    grid_hw: tuple[int, int],
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.is_tensor(q) or not torch.is_tensor(k):
        raise TypeError("q / k must be torch.Tensor")
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(f"q / k must be 4D [B, H, S, D], got {tuple(q.shape)} / {tuple(k.shape)}")

    grid_h = int(grid_hw[0])
    grid_w = int(grid_hw[1])
    seq_len = int(q.shape[-2])
    head_dim = int(q.shape[-1])
    if int(k.shape[-2]) != seq_len:
        raise ValueError(f"q / k sequence length mismatch: {seq_len} vs {int(k.shape[-2])}")
    if int(k.shape[-1]) != head_dim:
        raise ValueError(f"q / k head_dim mismatch: {head_dim} vs {int(k.shape[-1])}")
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4, got {head_dim}")
    if grid_h * grid_w != seq_len:
        raise ValueError(f"grid_hw={(grid_h, grid_w)} product {grid_h * grid_w} != seq_len {seq_len}")

    flat = torch.arange(seq_len, dtype=torch.long, device=q.device)
    pos_h = (flat // grid_w).to(torch.float32)
    pos_w = (flat % grid_w).to(torch.float32)
    inv_freq = _freq_table(head_dim, float(base)).to(device=q.device, dtype=torch.float32)

    q_rot = _rope_additive(q, pos_h, pos_w, inv_freq)
    k_rot = _rope_additive(k.to(q.device), pos_h, pos_w, inv_freq)
    return q_rot, k_rot
