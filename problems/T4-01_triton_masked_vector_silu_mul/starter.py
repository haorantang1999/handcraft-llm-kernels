"""T4-01 · 带边界掩码的融合 SwiGLU 激活乘法 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 gate: [B, S, D]（或任意形状，本题按 numel 展平处理），dtype ∈ {fp32, fp16, bf16}
    输入 up:   与 gate 完全一致（逐元素对齐，不做广播）
    输出 out:  与 gate 完全一致，dtype 必须与输入严格一致

    数学：
        out = silu(gate) * up = (gate * sigmoid(gate)) * up

要求
----
1. 必须手写一个 Triton kernel（@triton.jit + grid 启动），用 tl.sigmoid / tl.exp 等
   原语实现 SiLU，禁止调用 F.silu 等 PyTorch 高层融合 API。
2. 元素级运算必须在寄存器内以 float32 进行（tl.float32），写回时再转回输入 dtype。
3. 一维网格必须用 triton.cdiv 向上取整；load / store 都必须带 lane 级
   `mask = offsets < n_elements`，因为元素总数可能是质数（如 100003）。
4. 必须支持非连续（non-contiguous）输入张量。
5. 无 CUDA / 无 triton 的机器上，调用时应抛 RuntimeError("requires CUDA ...")，
   而不是在 import 阶段崩溃。
"""

import torch

try:  # 仅 GPU 机器上存在 triton；无卡环境只做静态校验
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU 静态校验环境
    triton = None
    tl = None


def triton_swiglu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """融合 SwiGLU 激活乘法：out = silu(gate) * up。

    Args:
        gate: [B, S, D] 或任意形状；dtype fp32/fp16/bf16；可为非连续张量。
        up:   与 gate 完全一致。

    Returns:
        out: 与 gate 同 shape / 同 dtype。
    """
    raise NotImplementedError("T4-01: 请手写带边界掩码的融合 SwiGLU Triton kernel")
