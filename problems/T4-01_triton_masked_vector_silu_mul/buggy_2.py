"""T4-01 · 静默 Bug 变体 2：Grid 用整除而非向上取整（尾部元素没被调度）。

代码可以正常 import、可以无异常跑完前向；当元素总数恰好是 BLOCK_SIZE 的整数倍时
（如常规 2048 元素）`n // BLOCK_SIZE` 与 `triton.cdiv(n, BLOCK_SIZE)` 完全相等，
结果与参考实现逐位一致。但 N=100003 时只启动了 97 个 block（覆盖 99328 个元素），
尾部 675 个元素所在的 block 从未被调度，对应输出保持 `torch.zeros_like` 的初值。

根因：grid 用了 `n // BLOCK_SIZE` 而不是 `triton.cdiv(n, BLOCK_SIZE)`。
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

_BLOCK_SIZE = 1024


def _require_cuda() -> None:
    if not torch.cuda.is_available() or not _HAS_TRITON:
        raise RuntimeError("requires CUDA: T4-01 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行")


if _HAS_TRITON:

    @triton.jit
    def _swiglu_mul_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        activated = gate * tl.sigmoid(gate) * up
        tl.store(out_ptr + offsets, activated, mask=mask)


def triton_swiglu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """融合 SwiGLU 激活乘法（变体 2：grid 整除，尾部 block 未启动）。"""
    _require_cuda()
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("gate / up 必须是 torch.Tensor")
    if tuple(gate.shape) != tuple(up.shape):
        raise ValueError(f"gate.shape={tuple(gate.shape)} 与 up.shape={tuple(up.shape)} 必须完全一致")
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    # 用 zeros 初始化，让"没被调度"的尾部元素暴露为确定性的 0
    out = torch.zeros_like(gate_c)
    n_elements = gate_c.numel()
    if n_elements == 0:
        return out
    # BUG: 整除而非向上取整，尾部不足一个 BLOCK_SIZE 的元素所在的 block 不会启动
    grid = (n_elements // _BLOCK_SIZE,)
    _swiglu_mul_kernel[grid](gate_c, up_c, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
    return out
