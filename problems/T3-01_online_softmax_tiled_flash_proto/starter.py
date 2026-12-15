"""T3-01 · 单趟分块 Online Softmax 与 FlashAttention 在线重缩放原型 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 q/k/v:  [B, H, S, D]   三者 shape 相同；本题为全注意力（非 causal）
    输入 block_size: int        K/V 的分块长度，可以整除 S 也可以不整除
    输出 out:    [B, H, S, D]   dtype 必须与 q.dtype 严格一致

    数学定义（每个 (b, h) 独立）：
        S_ij = (q_i · k_j) / sqrt(D)
        m_i  = max_j S_ij
        l_i  = Σ_j exp(S_ij - m_i)
        O_i  = Σ_j exp(S_ij - m_i) · v_j / l_i

要求
----
1. 必须用分块 + 在线 softmax 的单趟写法实现：循环切片 K_j/V_j（长度 block_size），
   在线维护 running_max m、running_sum l 与输出累加器 O，并在最大值变化时对已累加的
   O 与 l 做重缩放，最后再除以全局 l。
2. **禁止实例化完整的 [S, S] 注意力分数矩阵**（例如先算 q @ k.transpose(-1, -2)
   再整体 softmax）；每块只允许 [B, H, S, block_size] 量级的中间量。
3. 禁止调用 F.softmax / torch.softmax / F.scaled_dot_product_attention 等高层 API。
4. S 不能被 block_size 整除时，最后一块按实际长度切片，不得补零参与 softmax。
5. 必须支持非连续（non-contiguous）q/k/v 输入。
6. 统计量与累加器在 float32 中计算，输出前 cast 回输入 dtype；
   必须兼容 float16 / bfloat16 输入。
"""

from __future__ import annotations

import torch


def tiled_flash_attention_proto(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """q/k/v: [B, H, S, D] -> out: [B, H, S, D]，dtype 与 q 一致。

    语义见文件头部的维度契约；实现必须分块在线计算，禁止物化 [S, S] 矩阵。
    """
    raise NotImplementedError("T3-01: 请手写 tiled_flash_attention_proto")
