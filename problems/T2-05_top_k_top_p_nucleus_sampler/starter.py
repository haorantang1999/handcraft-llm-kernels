"""T2-05 · 自回归推理采样器：Temperature + Top-K + Top-P (Nucleus) 联合过滤 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 logits:  [B, V]   B = 当前 batch 的请求数，V = 词表大小
    输出 tokens:  [B]      dtype = torch.int64，每个元素是真实 token_id ∈ [0, V)

    参数：
        temperature : float，= 0.0 时退化为逐行确定性贪心 argmax；
                      > 0 时先对 logits 除以 temperature，再做后续过滤与采样。
        top_k       : int，保留概率最大的 K 个 token；0 表示关闭，K >= V 等价于关闭。
        top_p       : float，nucleus 采样阈值；1.0 表示关闭。
                      按概率降序取最小前缀集合，使其累计概率首次达到 top_p，
                      该前缀（含第一个跨越阈值的 token）即 nucleus，至少保留 argmax。
        generator   : Optional[torch.Generator]，采样随机源；
                      相同种子的 generator 必须产生逐位一致的结果。

要求
----
1. 温度缩放作用于 logits（logits / T），不是对 softmax 结果做除法。
2. Top-K 与 Top-P 在“按概率降序排列”的空间中完成过滤。
3. 过滤后的概率必须还原到原始词表索引后再采样，返回值是真实 token_id 而不是排序名次。
4. temperature = 0.0 必须在除法之前短路为 argmax，禁止出现 logits / 0。
5. 必须支持非连续（non-contiguous）logits 输入。
6. 必须支持 float16 / bfloat16 logits：统计量在 float32 中计算，输出仍为 int64。
"""

from __future__ import annotations

from typing import Optional

import torch


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """logits: [B, V] -> tokens: [B] (torch.int64)。

    语义见文件头部的维度契约；返回的每个元素必须是原始词表中的 token_id。
    """
    raise NotImplementedError("T2-05: 请手写 sample_next_token")
