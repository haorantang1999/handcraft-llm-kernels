"""T3-03 · 静默 Bug 变体 2：zero-point 未 round、未 clamp(0, 15)。

可以正常 import、无异常跑完；解包与反量化逻辑与参考实现完全一致，唯一的问题
出在 pack_int4_weights 的 zero-point 计算：直接把浮点结果截断成 int8。

根因：
    zeros = (-w_min / scale).to(torch.int8)
缺少 ``torch.round``（四舍五入）与 ``clamp(0, 15)``（无符号 Int4 表示域）。
- 向零截断与四舍五入在大量 group 上相差 1，返回的 zeros 与参考差 1；
  由于 q = round(w / scale) + zeros，packed 码字随之整体差 1。
- 对整组同号的权重，理论 zero-point 会越界（全正 < 0、全负 > 15），
  不 clamp 会让 q 大范围撞到 0/15 饱和边界，反量化出现整段直流偏移（DC offset）。

代码不会抛任何异常，只是结果静默偏移。
"""

from __future__ import annotations

import torch

INT4_QMIN = 0
INT4_QMAX = 15

_SCALE_EPS = 1e-8


def _validate_weight(weight: torch.Tensor, group_size: int) -> tuple[int, int, int, int]:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight 必须是 torch.Tensor，收到 {type(weight).__name__}")
    if weight.dim() != 2:
        raise ValueError(f"weight 必须是二维 [N, K]，收到 shape={tuple(weight.shape)}")
    if not weight.is_floating_point():
        raise TypeError(f"weight 必须是浮点张量，收到 dtype={weight.dtype}")
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError(f"group_size 必须为正整数，收到 {group_size}")
    n_rows = int(weight.shape[0])
    k_dim = int(weight.shape[1])
    if k_dim <= 0 or n_rows <= 0:
        raise ValueError(f"weight 形状非法：{tuple(weight.shape)}")
    if k_dim % 2 != 0:
        raise ValueError(f"K 必须能被 2 整除（两个 Int4 打包进一个 uint8），收到 K={k_dim}")
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} 必须能被 group_size={group_size} 整除")
    return n_rows, k_dim, group_size, k_dim // group_size


def pack_int4_weights(
    weight: torch.Tensor,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, k_dim, group_size, num_groups = _validate_weight(weight, group_size)

    with torch.no_grad():
        w = weight.detach().to(torch.float32)
        w_group = w.reshape(n_rows, num_groups, group_size)

        w_min = w_group.amin(dim=-1)
        w_max = w_group.amax(dim=-1)

        scale = ((w_max - w_min) / float(INT4_QMAX - INT4_QMIN)).clamp_min(_SCALE_EPS)
        # BUG: zero-point 直接截断成 int8 —— 没有 round、没有 clamp(0, 15)。
        zero_int = (-w_min / scale).to(torch.int8)

        q = torch.round(w_group / scale.unsqueeze(-1)) + zero_int.to(torch.float32).unsqueeze(-1)
        q = q.clamp(INT4_QMIN, INT4_QMAX).to(torch.uint8).reshape(n_rows, k_dim)

        low = q[:, 0::2]
        high = q[:, 1::2]
        packed = low | (high << 4)

        scales = scale.to(torch.float32).contiguous()
        zeros = zero_int.contiguous()

    return packed, scales, zeros


def unpack_and_dequant_int4(
    packed_qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    if not isinstance(packed_qweight, torch.Tensor):
        raise TypeError(f"packed_qweight 必须是 torch.Tensor，收到 {type(packed_qweight).__name__}")
    if packed_qweight.dim() != 2:
        raise ValueError(f"packed_qweight 必须是二维 [N, K // 2]，收到 shape={tuple(packed_qweight.shape)}")
    if packed_qweight.dtype != torch.uint8:
        raise TypeError(f"packed_qweight 必须是 torch.uint8，收到 dtype={packed_qweight.dtype}")

    group_size = int(group_size)
    n_rows, k_half = int(packed_qweight.shape[0]), int(packed_qweight.shape[1])
    k_dim = 2 * k_half
    if group_size <= 0 or k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} 必须能被 group_size={group_size} 整除")
    num_groups = k_dim // group_size
    expected_group_shape = (n_rows, num_groups)
    if tuple(scales.shape) != expected_group_shape:
        raise ValueError(f"scales 形状应为 {expected_group_shape}，收到 {tuple(scales.shape)}")
    if tuple(zeros.shape) != expected_group_shape:
        raise ValueError(f"zeros 形状应为 {expected_group_shape}，收到 {tuple(zeros.shape)}")

    with torch.no_grad():
        low = (packed_qweight & 0x0F).to(torch.float32)
        high = ((packed_qweight >> 4) & 0x0F).to(torch.float32)

        q = torch.stack((low, high), dim=-1).reshape(n_rows, k_dim)

        scale_per_k = scales.detach().to(torch.float32).repeat_interleave(group_size, dim=1)
        zero_per_k = zeros.detach().to(torch.float32).repeat_interleave(group_size, dim=1)
        dequant = (q - zero_per_k) * scale_per_k

    return dequant
