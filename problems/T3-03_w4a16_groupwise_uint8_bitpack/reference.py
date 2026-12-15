"""T3-03 · 官方参考实现：W4A16 group-wise 非对称量化与 uint8 双 Int4 打包/解包。

工业级设计要点（与 meta.yaml 的 edge_cases 一一对应）：

1. 统计量全部在 float32 中计算：FP16/BF16 权重先升到 float32 再求 group 内
   min/max、scale、zero-point，避免低精度下的舍入漂移（混合精度铁律）。
2. 非对称量化到无符号 Int4 [0, 15]：
       scale_g = max((max - min) / 15, eps)
       zero_g  = clamp(round(-min / scale_g), 0, 15)
       q       = clamp(round(w / scale_g) + zero_g, 0, 15)
   zero-point 必须先 round 成整数（kernel 里以整数形式参与整数减法与打包），
   再 clamp 到 uint4 值域 —— 对整组同号的权重，理论 zero-point 会跑到 [0, 15]
   之外，此时按无符号 4-bit 的表示域截断（W4A16 的固有取舍）。
3. 双 Int4 打包：沿 K 维把相邻两个码字塞进一个 uint8，偶数下标放低 4 位、
   奇数下标放高 4 位：``packed = low | (high << 4)``。括号显式写出，不依赖
   任何语言的运算符优先级。打包后长度恰好是 K // 2，显存严格减半。
4. 解包：``low = packed & 0x0F``、``high = (packed >> 4) & 0x0F``。
   高 4 位取完必须再 ``& 0x0F``：一旦中间张量是有符号类型，算术右移会把
   符号位补 1，把 0b1111 变成 -1 而不是 15。
5. 反量化：group 索引 = ``k // group_size``，用 ``repeat_interleave`` 把
   per-group 参数展开到 K 维后逐元素 ``(q - zero) * scale``，避免 Python 循环
   或 gather 索引带来的额外拷贝。
6. 量化不可导，全程 ``torch.no_grad()``；非连续输入靠 ``reshape`` 语义兜底。
"""

from __future__ import annotations

import torch

#: 无符号 Int4 的合法码字值域（4 bit -> 16 个电平）。
INT4_QMIN = 0
INT4_QMAX = 15

#: 全 0 / 常数 group 的 scale 兜底值，防止除零产生 Inf / NaN。
_SCALE_EPS = 1e-8


def _validate_weight(weight: torch.Tensor, group_size: int) -> tuple[int, int, int, int]:
    """校验 pack 的输入契约，返回 (N, K, group_size, num_groups)。"""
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
    """把 [N, K] 浮点权重量化成 group-wise 无符号 Int4，并两两打包进 uint8。

    Returns:
        packed_qweight: [N, K // 2] torch.uint8
        scales:         [N, K // group_size] torch.float32
        zeros:          [N, K // group_size] torch.int8（值域 [0, 15]）
    """
    n_rows, k_dim, group_size, num_groups = _validate_weight(weight, group_size)

    with torch.no_grad():
        # 1) 混合精度铁律：统计量统一在 float32 中计算。
        w = weight.detach().to(torch.float32)
        # reshape 语义兼容非连续输入（.view() 对 transpose 后的张量会直接报错）。
        w_group = w.reshape(n_rows, num_groups, group_size)

        w_min = w_group.amin(dim=-1)  # [N, G]
        w_max = w_group.amax(dim=-1)  # [N, G]

        # 2) 非对称量化：值域线性映射到 [0, 15]；常数 group 用 eps 兜底。
        scale = ((w_max - w_min) / float(INT4_QMAX - INT4_QMIN)).clamp_min(_SCALE_EPS)
        zero_int = torch.round(-w_min / scale).clamp(INT4_QMIN, INT4_QMAX)

        # 3) 码字：round(w / scale) + zero，再 clamp 回 uint4 值域。
        q = torch.round(w_group / scale.unsqueeze(-1)) + zero_int.unsqueeze(-1)
        q = q.clamp(INT4_QMIN, INT4_QMAX).to(torch.uint8).reshape(n_rows, k_dim)

        # 4) 双 Int4 打包：偶数下标 -> 低 4 位，奇数下标 -> 高 4 位。
        #    显式括号保证运算顺序（位或 < 移位 < 括号），不依赖语言优先级。
        low = q[:, 0::2]
        high = q[:, 1::2]
        packed = low | (high << 4)

        scales = scale.to(torch.float32).contiguous()
        zeros = zero_int.to(torch.int8).contiguous()

    return packed, scales, zeros


def unpack_and_dequant_int4(
    packed_qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """把打包的 uint8 权重解包成 Int4 码字并反量化回 float32。

    Returns:
        dequant: [N, K] torch.float32
    """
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
        # 1) 解包：低 4 位来自 packed & 0x0F；高 4 位必须再 & 0x0F，
        #    否则有符号张量的算术右移会把符号位补 1（0b1111 -> -1 而不是 15）。
        low = (packed_qweight & 0x0F).to(torch.float32)
        high = ((packed_qweight >> 4) & 0x0F).to(torch.float32)

        # 2) 按打包时的交错顺序还原：[low_0, high_0, low_1, high_1, ...] -> k=0,1,2,3...
        q = torch.stack((low, high), dim=-1).reshape(n_rows, k_dim)

        # 3) 把 per-group 参数展开到 K 维：group 索引 g = k // group_size。
        scale_per_k = scales.detach().to(torch.float32).repeat_interleave(group_size, dim=1)
        zero_per_k = zeros.detach().to(torch.float32).repeat_interleave(group_size, dim=1)
        dequant = (q - zero_per_k) * scale_per_k

    return dequant
