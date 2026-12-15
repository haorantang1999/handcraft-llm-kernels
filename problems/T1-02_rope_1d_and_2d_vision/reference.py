"""T1-02 · 官方参考实现：1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE（双轴独立旋转）。

工业级设计要点
--------------
1. 频率表只构造一次，与标准 1D RoPE 完全一致：
       inv_freq[j] = base ** (-2j / head_dim),  j = 0 .. head_dim/2 - 1
   2D 版本不重新发明频率，而是把这张长度 head_dim/2 的表切给两个视觉轴：
       H 轴 -> inv_freq[0 : D/4]      （高频段）
       W 轴 -> inv_freq[D/4 : D/2]    （低频段）
   这与 Qwen2-VL M-RoPE 的 ``mrope_section`` 切分思想一致（本题简化为两个等宽
   section），两个轴共享同一套频段、互不混叠。
2. head_dim 被切成两半：前 D/2 通道只由 H 坐标驱动，后 D/2 通道只由 W 坐标驱动；
   每一半内部再做一次 rotate_half（轴内配对 j <-> j + D/4）：
       rotate_half(x_half) = cat(-x_half[..., D/4:], x_half[..., :D/4])
   这正是"head_dim 前半部分分配给 H、后半部分分配给 W，各自独立旋转"。
3. 视觉 token 的位置严格按行主序展开：
       s = h * W + w,  h = s // W,  w = s % W
   因此网格不必是正方形（13x19 也必须正确），也不会依赖 W == H 的巧合。
4. RoPE 全程在 float32 中构造 cos/sin 并完成乘加，最后 cast 回 q/k 的原始 dtype，
   支持 fp16 / bf16；全程只用索引与 ``cat``，天然支持非连续张量，不依赖 ``view``。
5. q 与 k 走完全相同的旋转规则，head 数不同（GQA）时彼此独立，互不广播干扰。
"""

from __future__ import annotations

import torch


def _freq_table(head_dim: int, base: float) -> torch.Tensor:
    """标准 RoPE 频率表：长度 head_dim/2，第 j 项 = base ** (-2j/head_dim)。"""
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)
    return 1.0 / torch.pow(torch.tensor(float(base), dtype=torch.float32), exponent)


def _cos_sin(pos: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """由位置向量与频率表构造 [1, 1, S, d_half] 的 cos / sin 广播张量。

    cos/sin 内部复制一份（cat 两次）以配合 rotate_half 的通道配对语义。
    """
    angles = pos.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, d_half/2]
    cos = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)       # [S, d_half]
    sin = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """rotate_half 语义：后半段取负挪到前面，前半段原样挪到后面。"""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_axis(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """在同轴子空间内做一次 RoPE：x*cos + rotate_half(x)*sin。"""
    return x * cos + _rotate_half(x) * sin


def _rope_2d(
    t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    inv_freq: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """把 [B, H, S, D] 张量按 H/W 两个轴各自独立旋转，返回同 shape / 同 dtype。"""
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
    """2D 视觉 RoPE：H/W 两个空间轴共享频率表的两段，各自独立旋转。

    参数契约见 starter.py。非法输入（head_dim 不能切成两半、grid 乘积与
    序列长度不符）会显式抛 ``ValueError``，而不是静默广播出错误形状。
    """
    if not torch.is_tensor(q) or not torch.is_tensor(k):
        raise TypeError("q / k must be torch.Tensor")
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(f"q / k must be 4D [B, H, S, D], got {tuple(q.shape)} / {tuple(k.shape)}")
    if not float(base) > 0.0:
        raise ValueError(f"base must be positive, got {base!r}")

    grid_h = int(grid_hw[0])
    grid_w = int(grid_hw[1])
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_hw must be positive, got {(grid_h, grid_w)}")

    seq_len = int(q.shape[-2])
    head_dim = int(q.shape[-1])
    if int(k.shape[-2]) != seq_len:
        raise ValueError(f"q / k sequence length mismatch: {seq_len} vs {int(k.shape[-2])}")
    if int(k.shape[-1]) != head_dim:
        raise ValueError(f"q / k head_dim mismatch: {head_dim} vs {int(k.shape[-1])}")
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 (two axes x rotate_half), got {head_dim}")
    if grid_h * grid_w != seq_len:
        raise ValueError(f"grid_hw={(grid_h, grid_w)} product {grid_h * grid_w} != seq_len {seq_len}")
    if q.shape[0] != k.shape[0]:
        raise ValueError(f"q / k batch mismatch: {int(q.shape[0])} vs {int(k.shape[0])}")

    # 行主序展平：s = h * W + w  =>  h = s // W, w = s % W
    flat = torch.arange(seq_len, dtype=torch.long, device=q.device)
    pos_h = (flat // grid_w).to(torch.float32)
    pos_w = (flat % grid_w).to(torch.float32)

    inv_freq = _freq_table(head_dim, float(base)).to(device=q.device, dtype=torch.float32)
    q_rot = _rope_2d(q, pos_h, pos_w, inv_freq, head_dim)
    k_rot = _rope_2d(k.to(q.device), pos_h, pos_w, inv_freq, head_dim)
    return q_rot, k_rot
