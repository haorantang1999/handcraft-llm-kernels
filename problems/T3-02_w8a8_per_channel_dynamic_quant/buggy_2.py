"""T3-02 · 静默 Bug 变体 2：权重按输入通道 K 轴做 per-channel 量化（粒度错误）。

激活的 per-token 量化、int32 整数矩阵乘、反量化与 SQNR 全部正确，唯一的缺陷是
权重量化时把 amax 的归约轴写成了 dim=0（输入通道 K 轴），得到 [1, K] 的 scale：
同一输出通道的 K 个元素各自拥有不同的 scale，公共因子提不出求和号外，只能先把
权重反量化回 fp32 再乘；量化粒度从 per-output-channel 退化成 per-input-channel，
量化误差显著增大。代码不报错、不产生 NaN，只是精度静默劣化。

根因：``w32.abs().amax(dim=0, keepdim=True)`` 应为 ``dim=1``（[N, K] 的 N 轴）。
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

    # BUG: 沿 dim=0（输入通道 K 轴）取 amax，得到 [1, K] 的 scale —— 粒度错误
    w_absmax = w32.abs().amax(dim=0, keepdim=True)
    scale_w = (w_absmax / 127.0).clamp_min(_EPS)
    wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)

    x_absmax = x32.abs().amax(dim=-1, keepdim=True)
    scale_x = (x_absmax / 127.0).clamp_min(_EPS)
    xq = torch.round(x32 / scale_x).clamp(-127.0, 127.0).to(torch.int8)

    # 每个输出通道的 K 个元素 scale 不同，公共因子提不出来：只能先把权重反量化回 fp32
    w_dequant = wq.to(torch.float32) * scale_w
    y = torch.matmul(xq.to(torch.float32) * scale_x, w_dequant.transpose(0, 1))

    reference = torch.matmul(x32, w32.transpose(0, 1))
    signal = reference.pow(2).mean()
    noise = (y - reference).pow(2).mean()
    sqnr_db = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
    return y, sqnr_db
