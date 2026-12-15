"""T4-03 · RMSNorm + 残差相加融合前向 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x:        [..., D]，D = hidden_size，最后一维是归一化轴
    输入 residual: 与 x 完全一致
    输入 weight:   [D]（RMSNorm 的缩放 gamma）
    输入 eps:      float，默认 1e-6

    输出 (out, h) 二元组：
        h   = x + residual                     # 新残差流，shape/dtype 与 x 一致
        out = h / sqrt(mean(h^2, -1, keepdim=True) + eps) * weight
              # 归一化后再乘 weight；shape/dtype 与 x 一致

    注意：一次 kernel 启动就要同时产出 out 与 h（vLLM/SGLang 的
    fused_add_rmsnorm 语义），返回顺序必须是 (out, h)。

要求
----
1. 必须手写 Triton kernel（@triton.jit + grid 启动），禁止调用 F.rms_norm / nn.RMSNorm。
2. 一个 program 处理一整行：BLOCK_SIZE 取 triton.next_power_of_2(D)，
   越界 lane 的 load 用 mask + other=0.0 掩掉，且平方和必须只除以真实 D。
3. 归约统计量在 float32 中累加，rsqrt 也在 float32 中做，写回时还原输入 dtype。
4. 必须支持 D 非 2 次幂（如 3584）与 float16/bfloat16 大数值输入。
5. 必须支持非连续（non-contiguous）输入张量。
6. 无 CUDA / 无 triton 的机器上，调用时应抛 RuntimeError("requires CUDA ...")，
   而不是在 import 阶段崩溃。
"""

import torch

try:  # 仅 GPU 机器上存在 triton；无卡环境只做静态校验
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU 静态校验环境
    triton = None
    tl = None


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Add + RMSNorm 前向（单 kernel 同时输出 out 与 h）。

    Args:
        x:        [..., D]；dtype fp32/fp16/bf16；可为非连续张量。
        residual: 与 x 完全一致。
        weight:   [D]，与 x 同 dtype（或 fp32）。
        eps:      防除零常数。

    Returns:
        (out, h)：两者均与 x 同 shape / 同 dtype。
    """
    raise NotImplementedError("T4-03: 请手写 RMSNorm + 残差相加融合 Triton kernel")
