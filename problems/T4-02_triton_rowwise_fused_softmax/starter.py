"""T4-02 · Row-wise Fused Softmax —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x:  [M, N]，最后一维 N 是 softmax 归一化轴（N 可为 1300 这类非 2 次幂）
    输出 y:  [M, N]，dtype 与 x 严格一致

    数学（对每一行 r 独立）：
        m_r     = max_j x[r, j]
        y[r, j] = exp(x[r, j] - m_r) / sum_k exp(x[r, k] - m_r)

要求
----
1. 必须手写 Triton kernel（@triton.jit + grid 启动），禁止调用 F.softmax / torch.softmax
   等高层融合 API。
2. 一个 program 处理一整行：BLOCK_SIZE 取 triton.next_power_of_2(N)，越界列用
   mask 掩掉，且 `tl.load(..., mask=..., other=...)` 的填充值必须是 -inf。
3. 必须减去行最大值后再 exp（数值稳定），累加/除法在 float32 中完成，写回原 dtype。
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


def triton_fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """对最后一维做 row-wise softmax，单 kernel 融合。

    Args:
        x: [M, N]；dtype fp32/fp16/bf16；可为非连续张量；N 可为任意正整数。

    Returns:
        y: [M, N]，dtype 与 x 严格一致，每行和为 1。
    """
    raise NotImplementedError("T4-02: 请手写单次驻留 SRAM 的 row-wise fused softmax Triton kernel")
