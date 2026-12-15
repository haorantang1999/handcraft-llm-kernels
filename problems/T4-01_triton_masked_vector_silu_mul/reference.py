"""T4-01 · 官方参考实现：带边界掩码的融合 SwiGLU 激活乘法 Triton Kernel。

设计要点（工业级）：
1. 单个 Triton kernel 完成 `silu(gate) * up`：原生 PyTorch 需要两个 kernel 并在 HBM
   往返读写中间张量，融合后 HBM 访存从 5 次降到 3 次（纯 Memory-bound 算子的上限优化）。
2. 元素级运算在寄存器内提升到 float32：bf16 只有 7 bit 尾数，直接在低精度里算
   sigmoid 会引入 ~1e-3 量级的相对误差。
3. 一维展平网格 + lane 级掩码：
      grid    = triton.cdiv(n_elements, BLOCK_SIZE)   # 尾部块必须被启动
      mask    = offsets < n_elements                  # load / store 都必须带
   因此元素总数是质数（100003）时也不会越界读写。
4. 入口先做 CUDA / triton 可用性检查：import 本模块在无卡机器上不会失败，
   只有真正调用时才抛 RuntimeError —— 题库可以在 CPU 机器上做静态校验。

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

_BLOCK_SIZE = 1024


def _require_cuda() -> None:
    """无 CUDA / 无 triton 时优雅报错，而不是 import 阶段崩溃。"""
    if not torch.cuda.is_available() or not _HAS_TRITON:
        raise RuntimeError(
            "requires CUDA: T4-01 的 Triton kernel 只能在装有 NVIDIA GPU 且已安装 triton 的机器上执行"
        )


if _HAS_TRITON:

    @triton.jit
    def _swiglu_mul_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """out[i] = (gate[i] * sigmoid(gate[i])) * up[i]，全程 float32 计算。"""
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        # lane 级边界掩码：元素总数可以是质数，最后一个 block 必然不满
        mask = offsets < n_elements
        gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        # 手写 SiLU(gate) = gate * sigmoid(gate)，再与 up 逐元素相乘
        activated = gate * tl.sigmoid(gate) * up
        # 写回时由 Triton 隐式把 float32 结果 cast 回 out 的 dtype
        tl.store(out_ptr + offsets, activated, mask=mask)


def triton_swiglu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """融合 SwiGLU 激活乘法：out = silu(gate) * up（单 kernel，支持非连续输入）。

    Args:
        gate: [B, S, D] 或任意形状；dtype fp32/fp16/bf16；可为非连续张量。
        up:   与 gate 完全一致。

    Returns:
        out: 与 gate 同 shape / 同 dtype。
    """
    _require_cuda()
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("gate / up 必须是 torch.Tensor")
    if tuple(gate.shape) != tuple(up.shape):
        raise ValueError(f"gate.shape={tuple(gate.shape)} 与 up.shape={tuple(up.shape)} 必须完全一致")
    # 非连续输入先物化成连续内存，保证 kernel 内一维线性的地址计算成立
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.zeros_like(gate_c)  # 输出 dtype / device / shape 与输入严格一致
    n_elements = gate_c.numel()
    if n_elements == 0:
        return out
    # 向上取整：否则尾部不足一个 BLOCK_SIZE 的元素永远不会被调度
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _swiglu_mul_kernel[grid](gate_c, up_c, out, n_elements, BLOCK_SIZE=_BLOCK_SIZE)
    return out
