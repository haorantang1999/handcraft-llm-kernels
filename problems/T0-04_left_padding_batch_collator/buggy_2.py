"""T0-04 · 静默 Bug 变体 2：Left-Padding 后直接用 torch.arange(max_len) 当 position_ids。

这是一份"看起来很正确"的 collator：填充方向正确（右对齐、左侧 pad），
input_ids / attention_mask 与参考实现逐位一致，B=0、单条序列、batch 内所有序列
等长等场景下三个输出全部正确，不报错、不告警。

唯一缺陷在 position_ids：没有按 attention_mask 为每行从 0 重新累加，而是把
`torch.arange(max_len)` 广播到整个 batch。当 batch 内序列不等长时：
  - 短序列左侧 pad 位置拿到了非 0 的位置值（契约要求 pad 位置为 0）；
  - 真实 token 的位置从 L - len_i 开始，而不是从 0 开始 —— 首 token 的绝对位置
    随 batch 内最长序列漂移。批量 Decode / chunked prefill 依赖 position_ids
    与 KV Cache 写入位置严格对应，这是 RoPE 位置编排的经典事故。

根因：position_ids 未按"跳过左侧 pad、真实 token 从 0 严格递增"逐行构造。
"""

from __future__ import annotations

import torch


def collate_for_generation(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把变长 token 序列组批为左填充的 (input_ids, attention_mask, position_ids)。"""
    pad_id = int(pad_token_id)
    batch = [[int(token) for token in sequence] for sequence in sequences]
    batch_size = len(batch)

    if batch_size == 0:
        empty = torch.zeros((0, 0), dtype=torch.long)
        return empty, empty.clone(), empty.clone()

    max_len = max(len(sequence) for sequence in batch)
    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    position_ids = torch.zeros((batch_size, max_len), dtype=torch.long)

    for row, sequence in enumerate(batch):
        length = len(sequence)
        if length == 0:
            continue
        offset = max_len - length
        if sequence:
            input_ids[row, offset:] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, offset:] = 1

    # BUG：整行共用 arange(max_len)，没有跳过左侧 pad、也没有为每行从 0 重新计数。
    # 短序列的 pad 位置与非 0 位置值混杂，真实首 token 的位置变成 max_len - len_i。
    if max_len > 0:
        position_ids = torch.arange(max_len, dtype=torch.long).unsqueeze(0).expand(batch_size, max_len).clone()
    return input_ids, attention_mask, position_ids
