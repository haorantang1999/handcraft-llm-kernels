"""T1-02 · 静默 Bug 变体 2：频率幂指数步长写错（arange(0, D) 而非 arange(0, D, 2)）。

双轴切分、独立旋转、位置行主序、dtype 还原全部正确，唯一的缺陷在频率表的
幂指数：``torch.arange(0, head_dim) / head_dim`` 少了步长 2。形状完全合法，
代码不会报错，位置 0 附近也几乎无差异；但每个通道拿到的指数是 j/D 而不是
2j/D，等价于把整张频率表压成"波长约为正确值 2 倍"的错误频段，
相位误差随序列位置线性累积，中高频通道最先崩。

根因：exponent = arange(0, head_dim) / head_dim（应为 arange(0, head_dim, 2) / head_dim）。
"""

from __future__ import annotations

import torch


def _freq_table(head_dim: int, base: float) -> torch.Tensor:
    # BUG: arange 漏写步长 2，指数密度翻倍 -> 频率表被压缩到错误频段。
    exponent = torch.arange(0, head_dim, dtype=torch.float32) / float(head_dim)
    return 1.0 / torch.pow(torch.tensor(float(base), dtype=torch.float32), exponent)


def _cos_sin(pos: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    angles = pos.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)
    sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_axis(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


def _rope_2d(
    t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    inv_freq: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    dtype = t.dtype
    t32 = t.to(torch.float32)
    quarter = head_dim // 4
    freq_h = inv_freq[:quarter]
    freq_w = inv_freq[quarter : 2 * quarter]
    cos_h, sin_h = _cos_sin(pos_h, freq_h)
    cos_w, sin_w = _cos_sin(pos_w, freq_w)
    d_half = head_dim // 2
    out_h = _rotate_axis(t32[..., :d_half], cos_h, sin_h)
    out_w = _rotate_axis(t32[..., d_half:], cos_w, sin_w)
    return torch.cat((out_h, out_w), dim=-1).to(dtype)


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

    q_rot = _rope_2d(q, pos_h, pos_w, inv_freq, head_dim)
    k_rot = _rope_2d(k.to(q.device), pos_h, pos_w, inv_freq, head_dim)
    return q_rot, k_rot
