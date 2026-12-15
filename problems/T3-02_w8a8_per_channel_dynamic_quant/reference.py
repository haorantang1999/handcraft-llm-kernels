"""T3-02 · 官方参考实现：W8A8 对称 Per-Channel 权重量化 + Per-Token 激活量化线性层。

设计要点（工业级）：
1. 对称线性量化（int8，无 zero-point）：q = clamp(round(v / scale), -127, 127)，
   scale = max|v| / 127；对称量化让整数矩阵乘可以省掉 zero-point 修正项。
2. 权重量化轴是**输出通道 N**：scale_w 形状 [N, 1]（amax over K）。因为矩阵乘的
   归约轴是 K，只有 scale 只随 n 变化时才能把 scale 提到求和号外。
3. 激活量化轴是 **token (B, S)**：scale_x 形状 [B, S, 1]（amax over K）。
   per-token 动态量化天然吸收不同 token 之间的幅度差异（离群 token 不再污染其他 token）。
4. scale 一律 clamp_min(eps)：全 0 行 / 全 0 token 时 max|v| = 0，不加 eps 会出现 0/0 = NaN。
5. 整数矩阵乘必须先把 int8 提升为 int32：int8 单次乘积最大 16129，K 次累加必然溢出回绕。
6. 反量化在 float32 中做外积：y = Acc · scale_x · scale_w（[B,S,1] × [1,1,N] 广播），
   最后统计与 FP32 基准的 SQNR；分子分母加 eps，保证全 0 输入时 SQNR 有限（定义为 0 dB）。
"""

from __future__ import annotations

import torch

#: scale 的下限，防止全 0 行 / 全 0 token 出现 0/0 = NaN
_EPS = 1e-8

#: SQNR 分子/分母的数值保护（全 0 输入时 0/0 定义为 0 dB）
_POWER_EPS = 1e-12


def w8a8_quantized_matmul(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """W8A8 对称量化矩阵乘，返回 (y, sqnr_db)。"""
    if x.dim() != 3:
        raise ValueError(f"x 必须是三维 [B, S, K]，实际 shape={tuple(x.shape)}")
    if weight.dim() != 2:
        raise ValueError(f"weight 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}")
    if int(x.shape[-1]) != int(weight.shape[-1]):
        raise ValueError(f"归约轴 K 不一致：x.shape={tuple(x.shape)} vs weight.shape={tuple(weight.shape)}")
    num_out, red_dim = (int(s) for s in weight.shape)
    if num_out <= 0 or red_dim <= 0:
        raise ValueError("weight 的 N / K 必须为正数")

    x32 = x.to(torch.float32)
    w32 = weight.to(torch.float32)

    # ① 权重 per-output-channel 对称量化：scale_w [N, 1]（沿 K 轴取 amax）
    w_absmax = w32.abs().amax(dim=1, keepdim=True)
    scale_w = (w_absmax / 127.0).clamp_min(_EPS)
    wq = torch.round(w32 / scale_w).clamp(-127.0, 127.0).to(torch.int8)

    # ② 激活 per-token 对称量化：scale_x [B, S, 1]（沿 K 轴取 amax）
    x_absmax = x32.abs().amax(dim=-1, keepdim=True)
    scale_x = (x_absmax / 127.0).clamp_min(_EPS)
    xq = torch.round(x32 / scale_x).clamp(-127.0, 127.0).to(torch.int8)

    # ③ 整数矩阵乘：int8 -> int32 提升后累加，避免溢出回绕
    acc = torch.matmul(xq.to(torch.int32), wq.to(torch.int32).transpose(0, 1))

    # ④ 外积反量化：Acc[b,s,n] · scale_x[b,s] · scale_w[n]
    y = acc.to(torch.float32) * scale_x * scale_w.reshape(1, 1, num_out)

    # ⑤ SQNR：与 FP32 基准 Y_ref = X @ Wᵀ 比较
    reference = torch.matmul(x32, w32.transpose(0, 1))
    signal = reference.pow(2).mean()
    noise = (y - reference).pow(2).mean()
    sqnr_db = float(10.0 * torch.log10((signal + _POWER_EPS) / (noise + _POWER_EPS)))
    return y, sqnr_db
