"""T4-04 · 静默 Bug 变体 1：高低 4 位解包颠倒（偶/奇 K 索引与 nibble 错位）。

代码可以正常 import、可以无异常跑完前向；反量化公式、group scale/zero、点积归约
全部正确，shape / dtype 也完全合法。唯一的问题是 `tl.where` 的两个分支写反：
偶数 k 取到了高 4 位、奇数 k 取到了低 4 位，于是每对相邻权重被交换，
GEMV 结果随机偏移。不报错、不 NaN，只是数值静默错误。

根因：打包约定「低 4 位 = 偶数 k、高 4 位 = 奇数 k」，解包时高低颠倒。
"""

import torch

try:  # pragma: no cover - 仅 GPU 机器上可用
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    _HAS_TRITON = False


def _require_cuda() -> None:
    if not torch.cuda.is_available() or not _HAS_TRITON:
        raise RuntimeError("requires CUDA: T4-04 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行")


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
        n = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        mask = offs_k < k
        byte_idx = offs_k // 2
        packed = tl.load(qweight_ptr + n * k_packed + byte_idx, mask=mask, other=0)
        packed = packed.to(tl.int32)
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        # BUG: 高低 4 位取反了 —— 偶数 k 应取 low、奇数 k 应取 high
        code = tl.where((offs_k & 1) == 0, high, low)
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
    """W4A16 在线解包反量化 GEMV（变体 1：高低 4 位颠倒）。"""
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
    x_c = x.contiguous()
    qweight_c = packed_qweight.contiguous()
    scales_c = scales.contiguous()
    zeros_c = zeros.contiguous()
    out = torch.empty((1, n_rows), dtype=x.dtype, device=x.device)
    if n_rows == 0:
        return out
    block_k = triton.next_power_of_2(k)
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
