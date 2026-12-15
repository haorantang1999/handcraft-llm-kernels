"""T4-02 · 静默 Bug 变体 2：漏写减行最大值（大 logits 直接 exp 上溢）。

代码可以正常 import、可以无异常跑完前向；普通 N(0,1) 输入下 exp 不会溢出，
结果与参考实现几乎逐位一致（softmax 的平移不变性让数学上等价）。
但当 logits 达到 1e3~1e4 量级时，`tl.exp(x)` 在 float32 中直接上溢为 +Inf，
denominator=Inf，Inf/Inf=NaN。代码不报错，只输出整片 NaN。

根因：漏写 `x = x - tl.max(x, axis=0)` 这一步数值稳定化。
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
        raise RuntimeError("requires CUDA: T4-02 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行")


if _HAS_TRITON:

    @triton.jit
    def _row_softmax_kernel(
        x_ptr,
        out_ptr,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
        # BUG: 漏了 x = x - tl.max(x, axis=0)，大 logits 时 exp 直接溢出为 Inf
        numerator = tl.exp(x)
        denominator = tl.sum(numerator, axis=0)
        softmax = numerator / denominator
        tl.store(out_ptr + row * n_cols + cols, softmax, mask=mask)


def triton_fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """对最后一维做 row-wise softmax（变体 2：漏减行最大值）。"""
    _require_cuda()
    if not isinstance(x, torch.Tensor):
        raise TypeError("x 必须是 torch.Tensor")
    if x.dim() < 1:
        raise ValueError("x 至少要有 1 个维度")
    n_cols = int(x.shape[-1])
    if n_cols <= 0:
        raise ValueError(f"softmax 轴长度必须为正，实际为 {n_cols}")
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    n_rows = x_c.numel() // n_cols
    if n_rows == 0:
        return out
    block_size = triton.next_power_of_2(n_cols)
    _row_softmax_kernel[(n_rows,)](x_c, out, n_cols, BLOCK_SIZE=block_size)
    return out
