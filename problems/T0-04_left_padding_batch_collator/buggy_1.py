"""T0-04 · 静默 Bug 变体 1：误用训练常用的 Right-Padding（右侧填充）。

这是一份"看起来很正确"的 collator：dtype/shape 契约、attention_mask、position_ids
全部按规范构造，B=0、单条序列、batch 内所有序列等长等场景下输出与参考实现逐位一致，
不报错、不告警。

唯一缺陷在填充方向：它把 pad_token 填在每行**右侧**（序列左对齐），而自回归批量
Decode 的契约是 Left-Padding（序列右对齐）。当 batch 内存在不等长序列时，较短序列
的最后一个位置会变成 pad_token，调用方若按惯例取 `logits[:, -1, :]` 得到的是
pad 位置的分布；同时 input_ids / attention_mask / position_ids 的全部列语义与
参考实现不一致。

根因：把 SFT 训练习惯的 Right-Padding 直接照搬到批量自回归生成。
"""

from __future__ import annotations

import torch


def collate_for_generation(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把变长 token 序列组批为 (input_ids, attention_mask, position_ids)。"""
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
        # BUG：序列左对齐、pad 填在右侧（Right-Padding），
        # 与"右对齐 + 左侧 pad"的批量自回归生成契约相反。
        if sequence:
            input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, :length] = 1
        position_ids[row, :length] = torch.arange(length, dtype=torch.long)

    return input_ids, attention_mask, position_ids
