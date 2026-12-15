"""T4-02 · 静默 Bug 变体 1：越界填充值写成 other=0.0（污染 softmax 分母）。

代码可以正常 import、可以无异常跑完前向；当 N 是 2 的整数次幂时（如 256）
mask 全为真、不存在填充列，结果与参考实现逐位一致。但当 N=1300 时
BLOCK_SIZE=2048，748 个越界列被填成 0.0，减去行最大值后它们贡献
exp(-m_r) 到分母，整行概率被系统性缩小 —— 不报错、不告警，纯静默数值错误。

根因：`tl.load(..., other=0.0)` 的填充值应为 `-inf`。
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
        # BUG: 越界列填 0.0，减 max 后变成 exp(-m_r) 被计入分母
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        x = x - tl.max(x, axis=0)
        numerator = tl.exp(x)
        denominator = tl.sum(numerator, axis=0)
        softmax = numerator / denominator
        tl.store(out_ptr + row * n_cols + cols, softmax, mask=mask)


def triton_fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """对最后一维做 row-wise softmax（变体 1：越界填充值 0.0）。"""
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
