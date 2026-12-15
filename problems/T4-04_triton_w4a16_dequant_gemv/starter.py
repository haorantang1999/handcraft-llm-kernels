"""T4-04 · Triton W4A16 在线解包反量化 GEMV —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x:              [1, K]（Decode 阶段 batch=1），dtype ∈ {fp16, bf16, fp32}
    输入 packed_qweight: [N, K // 2]，torch.uint8
                         每字节低 4 位 = K 维偶数索引的 int4 code，
                         高 4 位 = 奇数索引的 int4 code
    输入 scales:         [N, ceil(K / group_size)]，与 x 同 dtype
    输入 zeros:          [N, ceil(K / group_size)]，与 x 同 dtype（无符号零点 [0, 15]）
    输入 group_size:     int，默认 32（不要求整除 K）

    输出 y:              [1, N]，dtype 与 x 严格一致

    数学：
        g       = k // group_size                          # 用原始 K 下标，不是字节下标
        q       = (packed[n, k // 2] >> (4 * (k % 2))) & 0x0F
        W_hat   = (q - zeros[n, g]) * scales[n, g]
        y[0, n] = sum_k x[0, k] * W_hat[n, k]

要求
----
1. 必须手写 Triton kernel（@triton.jit + grid 启动）：一个 program 负责一个输出 n，
   在寄存器内动态解包、反量化并完成 K 维点积归约。
2. 严禁在算子外部用 PyTorch 先把 int4 解压成 [N, K] FP16 矩阵再 matmul ——
   全程不得向 HBM 写出任何解压后的完整权重矩阵。
3. 解包必须正确区分高低 4 位与 K 维奇偶索引；group 索引必须用 k // group_size。
4. 归约在 float32 中累加，输出 dtype 还原为 x.dtype。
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


def triton_w4a16_gemv(
    x: torch.Tensor,
    packed_qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """W4A16 在线解包反量化 GEMV（Decode batch=1）。

    Args:
        x:              [1, K]，dtype fp16/bf16/fp32，K 必须为偶数。
        packed_qweight: [N, K // 2]，uint8。
        scales:         [N, ceil(K / group_size)]。
        zeros:          [N, ceil(K / group_size)]。
        group_size:     每组共享 scale/zero 的 K 元素个数。

    Returns:
        y: [1, N]，dtype 与 x 严格一致。
    """
    raise NotImplementedError("T4-04: 请手写 W4A16 在线解包反量化 GEMV Triton kernel")
