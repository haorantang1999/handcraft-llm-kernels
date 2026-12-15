"""T4-03 · 官方参考实现：RMSNorm + 残差相加融合前向 Triton Kernel。

设计要点（工业级，对齐 vLLM / SGLang 的 fused_add_rmsnorm）：
1. 一个 program 处理一整行：load x 与 residual，在寄存器里相加得到 h，
   一次 kernel 同时写回新残差 h 与归一化结果 out，省掉 h 的写后读 HBM 往返。
2. BLOCK_SIZE = next_power_of_2(D)：D=3584 -> 4096。越界 lane 用 mask + other=0.0
   掩掉，平方和因此不会被垃圾值污染；但**均值必须除以真实 D 而不是 BLOCK_SIZE**。
3. 统计量全部在 float32 中累加并做 rsqrt：FP16 下 |h|>256 时 h^2 会溢出成 Inf。
4. 写回时由 Triton 隐式把 float32 cast 回输出 dtype；out 与 h 的 dtype 与 x 严格一致。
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
            "requires CUDA: T4-03 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行"
        )


if _HAS_TRITON:

    @triton.jit
    def _add_rmsnorm_kernel(
        x_ptr,
        residual_ptr,
        h_ptr,
        weight_ptr,
        out_ptr,
        n_cols,
        inv_n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """h = x + residual；out = h * rsqrt(mean(h^2) + eps) * weight。"""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        # 越界 lane 用 other=0.0 置零，后面 sum(h*h) 才不会被垃圾值污染
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + residual
        # 新残差必须写回（下一层继续累加）
        tl.store(h_ptr + row * n_cols + cols, h, mask=mask)
        # 除以真实特征维度 D（inv_n_cols = 1.0 / D），不是扩充后的 BLOCK_SIZE
        mean_square = tl.sum(h * h, axis=0) * inv_n_cols
        inv_rms = tl.rsqrt(mean_square + eps)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = h * inv_rms * weight
        tl.store(out_ptr + row * n_cols + cols, normed, mask=mask)


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Add + RMSNorm 前向，单 kernel 同时输出 (out, h)。

    Args:
        x:        [..., D]；dtype fp32/fp16/bf16；可为非连续张量。
        residual: 与 x 完全一致。
        weight:   [D]，与 x 同 dtype（或 fp32）。
        eps:      防除零常数。

    Returns:
        (out, h)：两者均与 x 同 shape / 同 dtype。
    """
    _require_cuda()
    if not isinstance(x, torch.Tensor) or not isinstance(residual, torch.Tensor):
        raise TypeError("x / residual 必须是 torch.Tensor")
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight 必须是 torch.Tensor")
    if tuple(x.shape) != tuple(residual.shape):
        raise ValueError(f"x.shape={tuple(x.shape)} 与 residual.shape={tuple(residual.shape)} 必须一致")
    if x.dim() < 1:
        raise ValueError("x 至少要有 1 个维度")
    n_cols = int(x.shape[-1])
    if n_cols <= 0:
        raise ValueError(f"归一化轴长度必须为正，实际为 {n_cols}")
    if int(weight.numel()) != n_cols:
        raise ValueError(f"weight 元素数 {int(weight.numel())} 必须等于归一化维度 D={n_cols}")
    # 非连续输入先物化成连续内存，kernel 内才可以用 row * n_cols + cols 线性寻址
    x_c = x.contiguous()
    residual_c = residual.contiguous()
    weight_c = weight.contiguous()
    out = torch.empty_like(x_c)  # normed 输出：dtype / device / shape 与 x 严格一致
    h = torch.empty_like(x_c)  # 新残差：同样与 x 严格一致
    n_rows = x_c.numel() // n_cols
    if n_rows == 0:
        return out, h
    block_size = triton.next_power_of_2(n_cols)  # D=3584 -> 4096
    _add_rmsnorm_kernel[(n_rows,)](
        x_c,
        residual_c,
        h,
        weight_c,
        out,
        n_cols,
        1.0 / float(n_cols),  # 真实 D 的倒数（不是 1/BLOCK_SIZE！）
        float(eps),
        BLOCK_SIZE=block_size,
    )
    return out, h
