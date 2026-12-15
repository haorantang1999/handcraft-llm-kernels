"""T1-03 · 带 Causal Mask 的 Grouped-Query Attention (GQA) —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 x: [B, S, D]   （D = hidden_size = H_q * head_dim）
    输入 attention_mask: Optional[Tensor]，形状 [B, S]
        - dtype == bool 时：True 表示**有效** token，False 表示 padding
        - 其余 dtype 时：非 0 表示有效 token，0 表示 padding
        - None 表示整批都是有效 token（只有 causal mask）
    输出 y: [B, S, D]，dtype 与 x 严格一致

内部结构（必须逐字保持参数命名，判题引擎会用同一套确定性初始化）
----------------------------------------------------------------
    self.head_dim = hidden_size // num_q_heads
    self.q_proj: nn.Linear(D, D)                      # H_q 个 head
    self.k_proj: nn.Linear(D, H_kv * head_dim)        # H_kv 个 head
    self.v_proj: nn.Linear(D, H_kv * head_dim)        # H_kv 个 head
    self.o_proj: nn.Linear(D, D)

计算流程
--------
    1. q/k/v 投影后 reshape 成 [B, S, H, head_dim] 再 transpose(1, 2)，
       **transpose 之后必须 .contiguous() 再 view/reshape 回 [B, S, D]**。
    2. KV 头扩展：每个 KV 头被连续复制 group = H_q / H_kv 次
       （第 h 个 Q 头使用第 h // group 个 KV 头），必须用 repeat_interleave，
       不能用 repeat/tile。
    3. scores = q @ k^T / sqrt(head_dim)，形状 [B, H_q, S, S]。
    4. 先叠加 causal mask（上三角用 -inf 填充），再叠加 padding mask
       （被 padding 的 key 列用 -inf 填充），然后才做 softmax。
    5. 输出 -> transpose(1, 2) -> contiguous -> reshape [B, S, D] -> o_proj。

要求
----
1. 禁止使用 F.scaled_dot_product_attention / nn.MultiheadAttention 等高层融合 API。
2. 缩放因子必须是 1 / sqrt(head_dim)，不能写成 1 / head_dim 或漏除。
3. Causal mask 必须在 softmax **之前**用 -inf 施加（不能 softmax 之后再乘 0）。
4. 必须支持 S=1 的单步 Decode、非连续输入张量。
5. 本题 requires_grad=True：反向传播必须能回传到 x 与全部投影权重。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class CausalGQA(nn.Module):
    """带 causal mask 与 padding mask 的多头分组查询注意力。"""

    def __init__(self, hidden_size: int, num_q_heads: int, num_kv_heads: int, bias: bool = False) -> None:
        super().__init__()
        # TODO: 构造 q/k/v/o 四个投影层（head_dim = hidden_size // num_q_heads）
        raise NotImplementedError("T1-03: 请手写 CausalGQA.__init__")

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, S, D] -> [B, S, D]，dtype 与 x 严格一致。"""
        raise NotImplementedError("T1-03: 请手写 CausalGQA.forward")
