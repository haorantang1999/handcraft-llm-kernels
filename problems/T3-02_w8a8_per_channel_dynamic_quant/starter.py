"""T3-02 · W8A8 对称 Per-Channel 权重量化与 Per-Token 激活量化线性层 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x:       [B, S, K]   激活；最后一维 K 是矩阵乘归约轴
    输入 weight:  [N, K]      线性层权重（nn.Linear 布局，无转置）；第 0 维 N 是输出通道
    输出 y:       [B, S, N]   dtype = torch.float32
    输出 sqnr_db: python float，相对 FP32 基准 Y_ref = X @ Wᵀ 的信噪比（dB）

    量化语义（对称 int8，qmax = 127）：
        scale_w[n]     = max_k |W[n, k]| / 127           （per-output-channel，shape [N, 1]）
        Wq[n, k]       = clamp(round(W[n, k] / scale_w[n]), -127, 127)
        scale_x[b, s]  = max_k |X[b, s, k]| / 127        （per-token，shape [B, S, 1]）
        Xq[b, s, k]    = clamp(round(X[b, s, k] / scale_x[b, s]), -127, 127)
        scale 需 clamp_min(eps) 防止全 0 行 / 全 0 token 除零。

    计算：
        Acc[b, s, n] = Σ_k Xq[b, s, k] · Wq[n, k]        必须用 int32 累加
        y[b, s, n]   = Acc[b, s, n] · scale_x[b, s] · scale_w[n]
        sqnr_db      = 10 · log10( mean(Y_ref²) / mean((y - Y_ref)²) )

要求
----
1. 权重量化必须按输出通道（N 轴，amax over K）；激活量化必须按 token（K 轴，amax over K）。
2. 整数矩阵乘必须先把 int8 提升为 int32 再累加，禁止 int8/int16 直接累加。
3. 反量化必须用外积 scale_x * scale_w 在 fp32 中完成，输出 y 为 float32。
4. 必须支持非连续（non-contiguous）x / weight 输入。
5. 禁止调用 torch.quantize_per_tensor / torch.quantize_per_channel / bitsandbytes。
6. y 与 sqnr_db 必须是确定性的（同一输入必须给出逐位一致的结果）。
"""

from __future__ import annotations

import torch


def w8a8_quantized_matmul(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """x: [B, S, K]，weight: [N, K] -> (y: [B, S, N] float32, sqnr_db: float)。

    语义见文件头部的维度契约。
    """
    raise NotImplementedError("T3-02: 请手写 w8a8_quantized_matmul")
