"""T1-01 · 官方参考实现：混合精度安全版 RMSNorm + SwiGLU 前馈块。

设计要点（工业级）：
1. 归一化统计量（平方均值 + rsqrt）一律在 float32 中累加，避免 FP16 平方溢出。
2. 归一化结果 cast 回输入 dtype 后再进入 tensor-core 矩阵乘，避免 fp32 激活导致
   显存翻倍 / dtype mismatch。
3. SiLU 手写为 ``x * sigmoid(x)``（禁止 F.silu），并在 float32 中计算后落回原 dtype。
4. 权重 shape 遵循 nn.Linear 的 [out_features, in_features]。
5. 全程不依赖输入张量是否连续：所有算子都按逻辑形状工作。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def default_intermediate_size(hidden_size: int) -> int:
    """SwiGLU 的 8/3·d 规则；大模型场景对齐到 128 的倍数。"""
    hidden_size = int(hidden_size)
    raw = int(round(hidden_size * 8.0 / 3.0))
    align = 128 if hidden_size >= 512 else 8
    return max(align, ((raw + align - 1) // align) * align)


class RMSNormSwiGLUBlock(nn.Module):
    """``y = W_down( SiLU(W_gate · RMSNorm(x)) ⊙ (W_up · RMSNorm(x)) )``"""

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
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size / intermediate_size must be positive")

        self.weight = nn.Parameter(torch.ones(self.hidden_size))
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        """混合精度安全的 RMSNorm（对外暴露以便单测直接验证归一化语义）。"""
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
        return self.down_proj(hidden)
