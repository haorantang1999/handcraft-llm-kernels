"""T4-03 · 静默 Bug 变体 1：均方值错除以扩充后的 BLOCK_SIZE（而非真实 D）。

代码可以正常 import、可以无异常跑完前向；当 D 是 2 的整数次幂时
BLOCK_SIZE == D，结果与参考实现逐位一致。但 D=3584 时 BLOCK_SIZE=4096，
均值被低估 3584/4096 = 0.875，rsqrt 后整行输出系统性放大 ~6.9%。
不报错、不 NaN，只是"看起来正常"地偏大。

根因：host 侧把 `1.0 / BLOCK_SIZE` 当成均值的除数，而不是真实特征维度 D 的倒数。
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
        raise RuntimeError("requires CUDA: T4-03 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行")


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
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + residual
        tl.store(h_ptr + row * n_cols + cols, h, mask=mask)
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
    """融合 Add + RMSNorm 前向（变体 1：均值分母错用 BLOCK_SIZE）。"""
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
    x_c = x.contiguous()
    residual_c = residual.contiguous()
    weight_c = weight.contiguous()
    out = torch.empty_like(x_c)
    h = torch.empty_like(x_c)
    n_rows = x_c.numel() // n_cols
    if n_rows == 0:
        return out, h
    block_size = triton.next_power_of_2(n_cols)
    # BUG: 传进去的是 1/BLOCK_SIZE，而不是 1/D；D 非 2 次幂时均值被低估
    _add_rmsnorm_kernel[(n_rows,)](
        x_c,
        residual_c,
        h,
        weight_c,
        out,
        n_cols,
        1.0 / float(block_size),
        float(eps),
        BLOCK_SIZE=block_size,
    )
    return out, h
