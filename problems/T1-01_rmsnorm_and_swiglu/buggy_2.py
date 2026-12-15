"""T1-01 · 静默 Bug 变体 2：混合精度落点错误（输出 dtype 未还原）。

归一化、SiLU、矩阵乘全部算对，数值精度也完全正确，唯一的缺陷是 forward 最后
无脑把结果 ``.to(torch.float32)`` 返回。FP32 输入下行为完全正常；但 FP16/BF16
输入时破坏 dtype 契约 —— 真实推理框架会因此让激活常驻 fp32，显存翻倍并触发
后续 kernel 的 dtype mismatch。

根因：忘记 ``.to(dtype)`` 还原输入 dtype（中间统计量 float32 化后未回归原精度）。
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
        dtype = x.dtype
        x32 = x.to(torch.float32)
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_square + self.eps)
        normed = x32 * inv_rms * self.weight.to(torch.float32)
        return normed.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.rms_norm(x)
        dtype = normed.dtype
        gate = self.gate_proj(normed)
        up = self.up_proj(normed)
        gate32 = gate.to(torch.float32)
        activated = (gate32 * torch.sigmoid(gate32)).to(dtype)
        hidden = activated * up
        out = self.down_proj(hidden)
        # BUG: 强制返回 float32，破坏“输出 dtype == 输入 dtype”的契约。
        return out.to(torch.float32)
