"""T1-01 · 静默 Bug 变体 1：FP16 平方溢出（未把归一化统计量提升到 float32）。

代码可以正常 import、可以在 FP32 输入下跑出与参考实现**完全一致**的前向结果；
但当输入为 float16 且激活幅度较大（|x| >= 256）时，``x.pow(2)`` 在 fp16 中直接
溢出为 +Inf，``rsqrt(Inf) = 0``，整条归一化分支被静默清零 —— 不报错、不告警，
只在大激活/低精度场景下输出错误。

根因：``mean_square = x.pow(2).mean(-1)`` 使用了输入 dtype 而不是 float32。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def default_intermediate_size(hidden_size: int) -> int:
    hidden_size = int(hidden_size)
    raw = int(round(hidden_size * 8.0 / 3.0))
    align = 128 if hidden_size >= 512 else 8
    return max(align, ((raw + align - 1) // align) * align)


class RMSNormSwiGLUBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(
            intermediate_size if intermediate_size is not None else default_intermediate_size(hidden_size)
        )
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        # BUG: 平方与均值都在输入 dtype（fp16）里做 —— 大激活时直接溢出成 Inf。
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_square + self.eps)
        return x * inv_rms * self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.rms_norm(x)
        dtype = normed.dtype
        gate = self.gate_proj(normed)
        up = self.up_proj(normed)
        gate32 = gate.to(torch.float32)
        activated = (gate32 * torch.sigmoid(gate32)).to(dtype)
        hidden = activated * up
        return self.down_proj(hidden)
