"""T1-04 · 支持 Prefill 与增量 Decode 的 KV Cache 自回归注意力 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

接口契约
--------
    forward_with_kv_cache(
        q_proj, k_proj, v_proj, o_proj,   # 四个无 bias 的 nn.Linear 投影层
        x: torch.Tensor,                  # 本次调用的新 token: [B, T, D]
        past_kv: Optional[tuple[Tensor, Tensor]],   # 历史缓存 (past_k, past_v)
        rope_fn,                          # RoPE 可调用对象（见下）
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]

    投影层形状（head_dim = Dh，由 rope_fn.head_dim 给出）：
        q_proj: [H_q * Dh, D]     k_proj: [H_kv * Dh, D]
        v_proj: [H_kv * Dh, D]    o_proj: [D, H_q * Dh]
        => H_q = q_proj.out_features // Dh，H_kv = k_proj.out_features // Dh，D = x.shape[-1]

    past_kv：None 表示这是首个 Prefill 请求；否则
        past_k: [B, H_kv, past_len, Dh]，past_v: [B, H_kv, past_len, Dh]
        **past_k 中存的是已经施加过 RoPE 的 K（绝对位置 0 .. past_len-1），
        因此本次调用只允许对新产生的 K 施加 RoPE（绝对位置从 past_len 开始），
        绝不能对 past_k 再次旋转。**

    rope_fn：调用方式 rope_fn(t, position_offset) -> t_rot
        - t: [B, H, T, Dh]，position_offset: int，表示 t 中第 0 个 token 的绝对位置
        - 对最后一维 Dh 做标准 1D RoPE（rotate_half 语义），返回同 shape、同 dtype
        - 该对象带有 ``head_dim`` 属性，就是 Dh

    返回：
        out: [B, T, D]，dtype 与 x 严格一致
        (k_cache, v_cache): [B, H_kv, past_len + T, Dh]，k_cache 存**已旋转**的 K

计算契约
--------
    1. GQA：第 h 个 Q 头使用第 h // group 个 KV 头，group = H_q / H_kv。
    2. Causal mask 是**矩形右对齐下三角**：本次第 i 个 query 的绝对位置是
       past_len + i，它只能看到绝对位置 <= past_len + i 的 key。
       因此若 past_len > 0 且 T > 1（Chunked Prefill），mask 的形状必须是
       [T, past_len + T] 而不是 [T, T]。
    3. S=1 的逐 Token Decode 与 S=T 的 Prefill 必须走同一套代码路径。

要求
----
1. 禁止使用 F.scaled_dot_product_attention / nn.MultiheadAttention。
2. 支持非连续（transpose 后）的 x 输入。
3. 能通过引擎的反向传播探针（requires_grad 用例）。
"""

from __future__ import annotations

from typing import Optional

import torch


def forward_with_kv_cache(
    q_proj,
    k_proj,
    v_proj,
    o_proj,
    x: torch.Tensor,
    past_kv: Optional[tuple[torch.Tensor, torch.Tensor]],
    rope_fn,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """执行一次 Prefill / Chunked-Prefill / Decode 并返回 (输出, 更新后的 KV Cache)。"""
    raise NotImplementedError("T1-04: 请手写 forward_with_kv_cache")
