"""T0-04 · 自回归推理 Left-Padding 动态组批与 Position IDs 构造器 —— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

函数契约
--------
    collate_for_generation(sequences, pad_token_id) -> (input_ids, attention_mask, position_ids)

    输入:
        sequences:    list[list[int]]，一个 batch 的 token id 序列，长度可以互不相等（可为空 batch）
        pad_token_id: int，填充用的 token id

    输出（三者均为 torch.Tensor，shape 均为 [B, L]，dtype 均为 torch.long，B = len(sequences)，L = max(len(seq))）:
        input_ids:      [B, L]  int64
            Left-Padding（左填充）：每条序列右对齐，pad_token_id 填在每行**左侧**；
            这样每行最后一个位置永远是真实 token，Decode 时可直接取 logits[:, -1, :]。
        attention_mask: [B, L]  int64
            真实 token 位置为 1，左侧 pad 位置为 0。
        position_ids:   [B, L]  int64
            真实 token 严格从 0 开始递增（0, 1, ..., len_i-1），pad 位置一律为 0；
            禁止用 torch.arange(L) 直接广播整个 batch。

    边界:
        B = 0（空 batch）                 -> 返回三个 shape [0, 0] 的 long 张量
        batch 内所有序列长度相同/只有一条   -> 没有任何 pad，输出与 Right-Padding 等价
        长度为 0 的序列                    -> 整行 pad：input_ids=pad 值、mask=0、position=0

要求
----
1. 禁止使用 torch.nn.utils.rnn.pad_sequence、torch.nn.utils.pad_sequence 等现成组批 API，
   也禁止使用 transformers 的 DataCollator 系列。
2. 必须支持 batch 内序列长度互不相等，且不得修改调用方传入的 sequences。
3. 三个输出张量的 dtype 必须严格为 torch.long，shape 必须严格为 [B, L]。
4. position_ids 必须逐行跳过左侧 pad、从 0 严格递增；pad 位置必须为 0。
"""

from __future__ import annotations

import torch


def collate_for_generation(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把变长 token 序列组批为左填充的 (input_ids, attention_mask, position_ids)。"""
    raise NotImplementedError("T0-04: 请手写 Left-Padding collator 与 position_ids 构造")
