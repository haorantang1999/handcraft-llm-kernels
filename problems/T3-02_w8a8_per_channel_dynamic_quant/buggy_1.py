"""T3-02 · 静默 Bug 变体 1：int8 整数矩阵乘未提升到 int32，累加溢出回绕。

权重量化 / 激活量化 / 反量化 / SQNR 全部写对，唯一的缺陷是整数矩阵乘直接对两个
int8 张量做 ``torch.matmul``：单次乘积最大 127×127 = 16129 已远超 int8 上限 127，
K 次累加后按 mod 256 回绕。代码不报错、不产生 NaN，只在反量化后表现为数值错乱；
全 0 输入时累加恰为 0 反而正常，更隐蔽。

根因：``torch.matmul(xq, wq.transpose(0, 1))`` 少了 ``.to(torch.int32)`` 的累加提升。
"""

from __future__ import annotations

import torch

_EPS = 1e-8
_POWER_EPS = 1e-12


def w8a8_quantized_matmul(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """W8A8 对称量化矩阵乘，返回 (y, sqnr_db)。"""
    if x.dim() != 3:
        raise ValueError(f"x 必须是三维 [B, S, K]，实际 shape={tuple(x.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"weight 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}")
    if int(x.shape[-1]) != int(weight.shape[-1]):
        raise ValueError("归约轴 K 不一致")
    num_out, red_dim = (int(s) for s in weight.shape)
    if num_out <= 0 or red_dim <= 0:
        raise ValueError("weight 的 N / K 必须为正数")

    x32 = x.to(torch.float32)
    w32 = weight.to(torch.float32)

    w_absmax = w32.abs().amax(dim=1, keepdim=True)
    scale_w = (w_absmax / 127.0).clamp_min(_EPS)
    wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)

    x_absmax = x32.abs().amax(dim=-1, keepdim=True)
    scale_x = (x_absmax / 127.0).clamp_min(_EPS)
    xq = torch.round(x32 / scale_x).clamp(-127.0, 127.0).to(torch.int8)

    # BUG: 两个 int8 张量直接相乘累加，未提升到 int32 —— 内积瞬间整数溢出回绕
    acc = torch.matmul(xq, wq.transpose(0, 1))

    y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)

    reference = torch.matmul(x32, w32.transpose(0, 1))
    signal = reference.pow(2).mean()
    noise = (y - reference).pow(2).mean()
    sqnr_db = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
    return y, sqnr_db
