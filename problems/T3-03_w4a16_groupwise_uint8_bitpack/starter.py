"""T3-03 · 端侧核心：W4A16 Group-wise 量化与 uint8 双 Int4 位运算打包/解包 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

背景
----
端侧推理（llama.cpp / MLC / bnb 的 NF4/FP4 路径）为了把权重塞进手机内存，
会把 FP16 权重按 group 做非对称量化到 4 bit（无符号 [0, 15]），再把相邻两个
4-bit 码字位运算打包进一个 ``torch.uint8`` 字节。计算时在寄存器里解包、
反量化回 FP16 再送 tensor core 做乘加（W4A16 = 权重 4bit、激活 16bit）。

维度契约
--------
    pack_int4_weights(weight, group_size=32) -> (packed_qweight, scales, zeros)
        weight:        [N, K] 浮点张量（float32 / float16），K 必须能被 2 与 group_size 整除
        packed_qweight:[N, K // 2]  torch.uint8（相邻两个 Int4 打包进一个字节）
        scales:        [N, K // group_size]   torch.float32
        zeros:         [N, K // group_size]   torch.int8，整数 zero-point，合法值域 [0, 15]

    unpack_and_dequant_int4(packed_qweight, scales, zeros, group_size=32) -> dequant
        dequant:       [N, K]       torch.float32

数学定义（严格按此实现，判题会逐元素比对）
------------------------------------------
    沿 K 维每 group_size 个权重共享一组参数，group 索引 g = k // group_size：
        scale_g = max( (max(W_g) - min(W_g)) / 15, eps )      # eps 防全 0 group 除零
        zero_g  = clamp( round(-min(W_g) / scale_g), 0, 15 )  # 整数，存成 int8
        q       = clamp( round(W_g / scale_g) + zero_g, 0, 15 )   # 无符号 4-bit 码字
    反量化：
        W̃_g = (q - zero_g) * scale_g

    打包（K 为偶数）：
        偶数下标 k = 2j      -> 低 4 位
        奇数下标 k = 2j + 1  -> 高 4 位
        packed[:, j] = (q[:, 2j] & 0x0F) | ( (q[:, 2j+1] & 0x0F) << 4 )
        注意：位运算与移位的括号必须显式写清楚，不要依赖语言优先级。

    解包：
        q_even = packed & 0x0F
        q_odd  = (packed >> 4) & 0x0F

要求
----
1. 禁止使用 bitsandbytes / auto_gptq / awq 等现成量化库。
2. scale / zero-point / round / clamp 等统计量全部在 float32 中计算（混合精度铁律），
   返回的 scales 必须是 float32、zeros 必须是 int8、packed 必须是 uint8。
3. 打包后元素个数必须恰好是 ``weight.numel() // 2``（显存严格减半）。
4. 全 0 权重 / 常数 group 必须用 eps 兜底，不得出现除零、NaN 或 Inf。
5. 必须支持非连续（transpose 得到）的 weight 张量。
6. 量化是不可导操作：全程不构建 autograd 计算图（输出 requires_grad 为 False）。
"""

from __future__ import annotations

import torch


def pack_int4_weights(
    weight: torch.Tensor,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把 [N, K] 浮点权重量化成 group-wise 无符号 Int4，并两两打包进 uint8。

    Args:
        weight: [N, K] float32 / float16 / bfloat16；非连续张量也必须支持。
        group_size: 每多少个沿 K 相邻的权重共享一组 scale/zero。

    Returns:
        (packed_qweight, scales, zeros):
            packed_qweight: [N, K // 2] torch.uint8
            scales:         [N, K // group_size] torch.float32
            zeros:          [N, K // group_size] torch.int8，取值 [0, 15]
    """
    raise NotImplementedError("T3-03: 请手写 pack_int4_weights")


def unpack_and_dequant_int4(
    packed_qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """把打包的 uint8 权重解包成 Int4 码字并反量化回 float32。

    Args:
        packed_qweight: [N, K // 2] torch.uint8，偶数下标在低 4 位、奇数下标在高 4 位。
        scales: [N, K // group_size] torch.float32。
        zeros:  [N, K // group_size] torch.int8，合法值域 [0, 15]。
        group_size: 与 pack 时一致。

    Returns:
        dequant: [N, K] torch.float32，满足 ``dequant ≈ (q - zero) * scale``。
    """
    raise NotImplementedError("T3-03: 请手写 unpack_and_dequant_int4")
