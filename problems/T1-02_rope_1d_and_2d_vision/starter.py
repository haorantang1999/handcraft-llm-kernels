"""T1-02 · 1D 文本 RoPE 与 2D 动态分辨率视觉 RoPE —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 q: [B, H_q, S, D]   （H_q = query head 数）
    输入 k: [B, H_kv, S, D]  （H_kv = key/value head 数，GQA 场景下 H_kv != H_q）
    输入 grid_hw: tuple[int, int] = (H, W)，视觉特征图的高、宽，且 H * W == S
    输入 base: float = 10000.0，RoPE 频率底数

    输出 (q_rot, k_rot)：shape 与 q / k 完全一致，dtype 与输入严格一致。

旋转语义（2D 视觉 RoPE）
------------------------
    视觉 token 以行主序展平：第 s 个 token 对应 h = s // W, w = s % W。
    head_dim D 被切成两半：前 D/2 个通道只由 H 坐标驱动，后 D/2 个通道只由
    W 坐标驱动，两半各自独立做一次 rotate_half 语义的旋转：
        rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])
    其中 d 是当前这一半的长度。频率表与标准 1D RoPE 一致，长度为 D/2，
    两个轴分别使用这张表的前半段 / 后半段（各 D/4 个频率）。

要求
----
1. S 可能不是平方数，H 与 W 也不相等（例如 13 x 19），位置必须严格按行主序。
2. H_q 与 H_kv 可以不同（GQA），q / k 两路独立旋转，互不影响。
3. 必须支持非连续（non-contiguous）输入张量，不得依赖 .view()。
4. 必须兼容 float16 / bfloat16 输入：cos/sin 与乘加在 float32 中完成后
   再还原为输入 dtype，输出 dtype 必须与输入严格一致。
5. 本题没有禁用 API（banned_calls 为空），但禁止调用任何现成的 RoPE 实现。
"""

from __future__ import annotations

import torch


def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    grid_hw: tuple[int, int],
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 q / k 施加 2D 视觉 RoPE。

    Args:
        q: [B, H_q, S, D]，S = H * W。
        k: [B, H_kv, S, D]，S 与 D 必须与 q 一致。
        grid_hw: (H, W)，视觉特征图尺寸。
        base: RoPE 频率底数。

    Returns:
        (q_rot, k_rot)，shape 与 q / k 一致，dtype 与输入一致。
    """
    raise NotImplementedError("T1-02: 请手写 apply_2d_rope")
