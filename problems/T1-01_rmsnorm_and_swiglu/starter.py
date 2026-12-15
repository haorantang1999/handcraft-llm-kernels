"""T1-01 · 混合精度安全版 RMSNorm 与 SwiGLU 前馈网络 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x:  [B, S, D]   D = hidden_size，归一化沿最后一维 D
    输出 y:  [B, S, D]   dtype 必须与 x.dtype 严格一致

    内部：
        RMSNorm(x) = x / sqrt(mean(x^2, -1, keepdim=True) + eps) * weight
        gate       = W_gate @ RMSNorm(x)          [B, S, H]
        up         = W_up   @ RMSNorm(x)          [B, S, H]
        y          = W_down @ (silu(gate) * up)   [B, S, D]

    其中 H = intermediate_size（未给出时按 SwiGLU 的 8/3·D 规则推导并对齐）。

要求
----
1. 禁止调用 F.rms_norm / nn.RMSNorm / F.layer_norm / nn.LayerNorm / F.silu / F.gelu。
2. silu 必须手写为 x * torch.sigmoid(x)。
3. 必须兼容 float16 / bfloat16 输入：归一化的统计量要在 float32 中计算。
4. 必须支持非连续（non-contiguous）输入张量。
5. 输出 dtype 必须还原为输入 dtype。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNormSwiGLUBlock(nn.Module):
    """RMSNorm -> SwiGLU 前馈块（无残差，输出维度 = 输入维度）。"""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        raise NotImplementedError("T1-01: 请手写 RMSNormSwiGLUBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, S, D] -> y: [B, S, D]，dtype 与 x 保持一致。"""
        raise NotImplementedError("T1-01: 请手写 RMSNormSwiGLUBlock.forward")
