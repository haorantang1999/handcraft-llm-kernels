"""T0-04 · 官方参考实现：自回归推理 Left-Padding 动态组批与 Position IDs 构造器。

工业级设计要点
--------------
1. **Left-Padding（左填充）**：batch 内所有序列右对齐，pad_token 填在每行左侧。
   这样每一行的"最后一个位置"永远是真实 token，Decode 阶段可以直接用
   `logits[:, -1, :]` 取下一步分布，不需要按每条序列的实际长度做 gather。
2. **attention_mask**：真实 token 位置为 1，左侧 pad 位置为 0，shape [B, L]。
3. **position_ids**：真实 token 严格从 0 开始递增（0, 1, ..., len_i-1），
   pad 位置统一填 0。绝不能用 torch.arange(L) 直接广播 —— 那会让首 token 的
   绝对位置变成 L - len_i，随 batch 内最长序列漂移，并与 KV Cache 的写入位置、
   chunked prefill 的 past_len 对不上。
4. **dtype 契约**：三个输出张量一律 torch.long（int64），形状严格 [B, L]。
5. **边界**：
   - 空 batch（B=0）返回三个 [0, 0] 的 long 张量；
   - 单条序列 / 所有序列等长时没有左侧 pad，输出与 Right-Padding 结果一致；
   - 长度为 0 的序列整行都是 pad：input_ids=pad_token_id、mask=0、position=0；
   - 不修改输入 list（只读取 token 值，不原地改动调用方数据）。

返回契约
--------
    (input_ids, attention_mask, position_ids)
    三者均为 torch.Tensor，shape 均为 [B, L]，dtype 均为 torch.long。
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

    # 空 batch：三个 [0, 0] 空张量，dtype 必须仍是 long。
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
            continue  # 长度为 0 的序列整行保持 pad / mask=0 / position=0
        offset = max_len - length  # 左侧 pad 个数：序列右对齐
        if sequence:
            input_ids[row, offset:] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, offset:] = 1
        # 真实 token 的 position 从 0 严格递增；pad 位置保持 0。
        position_ids[row, offset:] = torch.arange(length, dtype=torch.long)

    return input_ids, attention_mask, position_ids
