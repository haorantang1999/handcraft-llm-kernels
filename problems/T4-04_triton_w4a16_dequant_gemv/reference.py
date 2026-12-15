"""T4-04 · 官方参考实现：Triton W4A16 在线解包反量化 GEMV（Decode batch=1）。

设计要点（工业级，对齐 GPTQ / AWQ 的 W4A16 推理内核）：
1. 一个 program 负责一个输出通道 n：沿 K 维加载 packed uint8（每字节 2 个 int4），
   在寄存器里用位运算解包高低 4 位，再按 group 索引取 scale / zero-point 反量化，
   与 x 完成点积归约 —— 解压后的 FP16 权重从不写回 HBM。
2. nibble 序必须与打包端严格一致：低 4 位 = 偶数 k，高 4 位 = 奇数 k。
3. group 索引必须用原始 K 元素：g = k // group_size；若误用字节下标
   (k // 2) // group_size，等价于把 group 宽度当成 2*group_size，scale 会错位一半。
4. 归约在 float32 中完成；uint8 先零扩展到 int32 再 `& 0x0F`，保证无符号语义。
5. 入口先做 CUDA / triton 可用性检查，无卡机器上 import 不会失败。

注意：`from __future__ import annotations` 会推迟注解求值，破坏 Triton 对
`tl.constexpr` 形参的识别，因此本文件刻意不使用它。
"""

import torch

try:  # pragma: no cover - 仅 GPU 机器上可用
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001 - 无卡机器上 triton 可能缺失或加载失败
    triton = None
    tl = None
    _HAS_TRITON = False


def _require_cuda() -> None:
    """无 CUDA / 无 triton 时优雅报错，而不是 import 阶段崩溃。"""
    if not torch.cuda.is_available() or not _HAS_TRITON:
        raise RuntimeError(
            "requires CUDA: T4-04 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行"
        )


if _HAS_TRITON:

    @triton.jit
    def _w4a16_gemv_kernel(
        x_ptr,
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        out_ptr,
        k,
        k_packed,
        num_groups,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """y[n] = sum_k x[k] * ((unpack(qweight[n, k//2]) - zero[n, g]) * scale[n, g])。"""
        n = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        mask = offs_k < k
        # 每个 packed 字节覆盖 2 个原始 K 元素：byte_idx = k // 2
        byte_idx = offs_k // 2
        packed = tl.load(qweight_ptr + n * k_packed + byte_idx, mask=mask, other=0)
        # uint8 -> int32 零扩展后再掩码，保证高位右移不会带符号位污染
        packed = packed.to(tl.int32)
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        # 约定：偶数 k 取低 4 位，奇数 k 取高 4 位
        code = tl.where((offs_k & 1) == 0, low, high)
        # group 索引按原始 K 元素数计算（不是 packed 字节数！）
        group_idx = offs_k // GROUP_SIZE
        scale = tl.load(scales_ptr + n * num_groups + group_idx, mask=mask, other=0.0).to(tl.float32)
        zero = tl.load(zeros_ptr + n * num_groups + group_idx, mask=mask, other=0.0).to(tl.float32)
        dequant = (code.to(tl.float32) - zero) * scale
        x = tl.load(x_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        acc = tl.sum(dequant * x, axis=0)
        tl.store(out_ptr + n, acc)


def triton_w4a16_gemv(
    x: torch.Tensor,
    packed_qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """W4A16 在线解包反量化 GEMV（Decode batch=1，单 kernel 寄存器内反量化）。

    Args:
        x:              [1, K]，dtype fp16/bf16/fp32，K 必须为偶数。
        packed_qweight: [N, K // 2]，uint8。
        scales:         [N, ceil(K / group_size)]。
        zeros:          [N, ceil(K / group_size)]。
        group_size:     每组共享 scale/zero 的 K 元素个数。

    Returns:
        y: [1, N]，dtype 与 x 严格一致。
    """
    _require_cuda()
    if not isinstance(x, torch.Tensor) or not isinstance(packed_qweight, torch.Tensor):
        raise TypeError("x / packed_qweight 必须是 torch.Tensor")
    if not isinstance(scales, torch.Tensor) or not isinstance(zeros, torch.Tensor):
        raise TypeError("scales / zeros 必须是 torch.Tensor")
    if x.dim() != 2 or int(x.shape[0]) != 1:
        raise ValueError(f"x 必须是 [1, K] 的 Decode 输入，实际 shape={tuple(x.shape)}")
    k = int(x.shape[1])
    if k <= 0 or k % 2 != 0:
        raise ValueError(f"K 必须为正偶数（int4 两两打包），实际 K={k}")
    if packed_qweight.dtype != torch.uint8:
        raise TypeError(f"packed_qweight 必须是 uint8，实际 {packed_qweight.dtype}")
    if packed_qweight.dim() != 2:
        raise ValueError(f"packed_qweight 必须是二维 [N, K // 2]，实际 {tuple(packed_qweight.shape)}")
    n_rows = int(packed_qweight.shape[0])
    if int(packed_qweight.shape[1]) != k // 2:
        raise ValueError(f"packed_qweight 第二维必须是 K // 2 = {k // 2}，实际 {int(packed_qweight.shape[1])}")
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError(f"group_size 必须为正，实际 {group_size}")
    num_groups = (k + group_size - 1) // group_size
    if tuple(scales.shape) != (n_rows, num_groups) or tuple(zeros.shape) != (n_rows, num_groups):
        raise ValueError(
            f"scales / zeros 必须是 [N, ceil(K / group_size)] = [{n_rows}, {num_groups}]，"
            f"实际 scales={tuple(scales.shape)}, zeros={tuple(zeros.shape)}"
        )
    # 非连续输入先物化成连续内存，kernel 内才能用线性寻址
    x_c = x.contiguous()
    qweight_c = packed_qweight.contiguous()
    scales_c = scales.contiguous()
    zeros_c = zeros.contiguous()
    out = torch.empty((1, n_rows), dtype=x.dtype, device=x.device)
    if n_rows == 0:
        return out
    # 一个 program 负责一个输出通道 n，沿 K 维做归约
    block_k = triton.next_power_of_2(k)
    # BLOCK_K 可能小到 32（K=32 的单 group 用例），此时用 1 个 warp 避免线程数超过 block
    num_warps = 1 if block_k <= 64 else 4
    _w4a16_gemv_kernel[(n_rows,)](
        x_c,
        qweight_c,
        scales_c,
        zeros_c,
        out,
        k,
        k // 2,
        num_groups,
        GROUP_SIZE=group_size,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return out
