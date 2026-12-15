"""T2-01 · 多轮对话 SFT Shift-Logits 交叉熵 Loss —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

维度契约
--------
    输入 logits: [B, S, V]   V = 词表大小
    输入 labels: [B, S]      dtype = torch.int64
    输出 loss:   标量 0-dim Tensor，dtype = torch.float32

    自回归语言建模要求"位置 t-1 的 logits 预测位置 t 的 label"，
    因此 B、S 两个轴的错位关系必须严格正确。
    ignore_index = -100 的位置不参与 loss（prompt / padding / 图像 patch）。

要求
----
1. 禁止调用 F.cross_entropy / nn.CrossEntropyLoss / F.log_softmax，必须手写
   数值稳定的 log-sum-exp（logits 同时出现 ±1000 时输出必须有限）。
2. 分母必须是"有效（非 ignore_index）token 的个数"，而不是 B*(S-1)。
3. 整个 batch 没有任何有效 token 时必须返回 0.0，且不得产生 NaN / Inf。
4. 必须支持非连续（non-contiguous）的 logits / labels 张量。
5. 返回的 loss 必须与 logits 保持计算图连接，可直接 .backward()。
6. 支持低精度 logits 输入（内部提升到 float32 计算），返回标量统一为 float32。
"""

from __future__ import annotations

import torch


def causal_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """logits: [B, S, V]，labels: [B, S] -> 标量 loss（float32）。

    返回对有效 token 求平均的 shift 交叉熵；
    全部 token 被 ignore 时返回 0.0。
    """
    raise NotImplementedError("T2-01: 请手写 causal_sft_loss")
