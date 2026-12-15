"""T4-01 · 静默 Bug 变体 1：尾部 lane 级掩码失效（最后不足一块的元素没写回）。

代码可以正常 import、可以无异常跑完前向；当元素总数能被 BLOCK_SIZE=1024 整除时
（如常规 2048 元素）结果与参考实现逐位一致。但当元素总数是质数（如 100003）时，
store 的掩码被写成了"按整块对齐后的长度"，最后一块里剩余的有效 lane 全部被误掩掉，
输出尾巴保持 `torch.zeros_like` 的初值 —— 不报错、不告警，只是数值静默错误。

根因：`tl.store` 没有使用 lane 级 `mask = offsets < n_elements`，而是用了
`(n_elements // BLOCK_SIZE) * BLOCK_SIZE` 作为上界，等价于尾部掩码整体失效。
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
        aligned = (n_elements // BLOCK_SIZE) * BLOCK_SIZE
        # BUG: store 的 lane 掩码被整块对齐长度截断，尾部有效元素从未写回
        tl.store(out_ptr + offsets, activated, mask=offsets < aligned)


def triton_swiglu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """融合 SwiGLU 激活乘法（变体 1：尾部掩码按整块对齐截断）。"""
    _require_cuda()
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("gate / up 必须是 torch.Tensor")
    if tuple(gate.shape) != tuple(up.shape):
        raise ValueError(f"gate.shape={tuple(gate.shape)} 与 up.shape={tuple(up.shape)} 必须完全一致")
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    # 用 zeros 初始化，让"没被写回"的尾部元素暴露为确定性的 0
    out = torch.zeros_like(gate_c)
    n_elements = gate_c.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _swiglu_mul_kernel[grid](gate_c, up_c, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
    return out
