"""T4-02 · 官方参考实现：单次驻留 SRAM 的 Row-wise Fused Softmax Triton Kernel。

设计要点（工业级）：
1. 一个 program 负责一整行：整行一次性 load 进寄存器/SRAM，用寄存器内的
   `tl.max` / `tl.exp` / `tl.sum` 完成三步归约，中间结果不落 HBM。
2. BLOCK_SIZE 用 `triton.next_power_of_2(N)`：N=1300 时 BLOCK_SIZE=2048，
   越界列由 lane 级 mask 掩掉，填充值必须是 `-inf` —— 若填 0.0，
   exp(0)=1 会被 `tl.sum` 计入分母，整行概率都会错。
3. 数值稳定：先减去行最大值再 exp，保证自变量 ≤ 0、exp 结果 ∈ (0, 1]，
   大幅值 logits 也不会溢出。
4. 全程 float32 计算，写回时由 Triton 隐式 cast 回输出 dtype。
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
            "requires CUDA: T4-02 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行"
        )


if _HAS_TRITON:

    @triton.jit
    def _row_softmax_kernel(
        x_ptr,
        out_ptr,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        """一个 program 处理一行：load 整行 -> 减最大值 -> exp -> 归一化 -> 写回。"""
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        # 越界填充列必须是 -inf：0.0 会让 exp(0)=1 被错误计入 softmax 分母
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf")).to(tl.float32)
        # 数值稳定：减去行最大值，保证 exp 的自变量 <= 0，不会上溢
        x = x - tl.max(x, axis=0)
        numerator = tl.exp(x)
        denominator = tl.sum(numerator, axis=0)
        softmax = numerator / denominator
        # 写回时由 Triton 隐式把 float32 cast 回输出 dtype
        tl.store(out_ptr + row * n_cols + cols, softmax, mask=mask)


def triton_fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """对最后一维做 row-wise softmax，单 kernel 融合（支持非连续输入）。

    Args:
        x: [M, N]；dtype fp32/fp16/bf16；可为非连续张量；N 可为任意正整数。

    Returns:
        y: [M, N]，dtype 与 x 严格一致，每行和为 1。
    """
    _require_cuda()
    if not isinstance(x, torch.Tensor):
        raise TypeError("x 必须是 torch.Tensor")
    if x.dim() < 1:
        raise ValueError("x 至少要有 1 个维度")
    n_cols = int(x.shape[-1])
    if n_cols <= 0:
        raise ValueError(f"softmax 轴长度必须为正，实际为 {n_cols}")
    # 非连续输入先物化成连续内存，kernel 内才可以用 row * n_cols + cols 线性寻址
    x_c = x.contiguous()
    out = torch.empty_like(x_c)  # 输出 dtype / device / shape 与输入严格一致
    n_rows = x_c.numel() // n_cols
    if n_rows == 0:
        return out
    # 整行必须装进一个 block：N=1300 -> 2048；N=256 -> 256
    block_size = triton.next_power_of_2(n_cols)
    _row_softmax_kernel[(n_rows,)](x_c, out, n_cols, BLOCK_SIZE=block_size)
    return out
