"""T0-03 · 静默 Bug 变体 1：编码阶段按序列从左到右单趟替换，而非按 merge 优先级合并。

这是一份"看起来完全正确"的 BPE 实现：字母表分配、频次统计（含重叠窗口）、
每轮合并、merge 表记录、非重叠替换全部与参考实现一致。在"文本只用到第一轮 merge"
或"merge 之间互不影响"的输入上，编码结果与参考实现逐位相同，不报错、不告警。

唯一缺陷在编码阶段：它没有按 merge 优先级逐轮重放，而是只做了一趟从左到右的
扫描，遇到 merge 表里存在的相邻 pair 就立即合并、然后跳过这两个符号。
后果：
  1. 已经产出的合并 token 不会再和后续 merge 表里的邻居结合
     （优先级算法会：先合并 (b,c)->X，下一轮再把 a 与 X 合并成 (a,X)）；
  2. 字符串中更靠左的低优先级 pair 可能被提前合并，破坏高优先级 pair 的出现。
因此分词结果与标准 BPE 不一致，但 token id 全部落在合法范围内。

根因：把"按 merge 优先级逐轮应用"错误实现成"单趟贪心合并"。
"""

from __future__ import annotations


def _count_pairs(word_freq: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for symbols, freq in word_freq.items():
        size = len(symbols)
        for index in range(size - 1):
            pair = (symbols[index], symbols[index + 1])
            counts[pair] = counts.get(pair, 0) + freq
    return counts


def _apply_pair_merge(
    symbols: tuple[int, ...] | list[int],
    pair: tuple[int, int],
    merged_id: int,
) -> list[int]:
    left_id, right_id = pair
    merged: list[int] = []
    index = 0
    size = len(symbols)
    while index < size:
        if (
            index + 1 < size
            and symbols[index] == left_id
            and symbols[index + 1] == right_id
        ):
            merged.append(merged_id)
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return merged


def _train(
    corpus: list[str],
    num_merges: int,
) -> tuple[dict[str, int], list[tuple[int, int, int]]]:
    alphabet = sorted({character for word in corpus for character in word})
    char_to_id = {character: index for index, character in enumerate(alphabet)}
    id_to_symbol = {index: character for index, character in enumerate(alphabet)}

    word_freq: dict[tuple[int, ...], int] = {}
    for word in corpus:
        if not word:
            continue
        symbols = tuple(char_to_id[character] for character in word)
        word_freq[symbols] = word_freq.get(symbols, 0) + 1

    merges: list[tuple[int, int, int]] = []
    next_id = len(alphabet)
    for _round in range(num_merges):
        counts = _count_pairs(word_freq)
        if not counts:
            break

        best_pair: tuple[int, int] | None = None
        best_count = -1
        for pair, count in counts.items():
            if best_count < 0 or count > best_count:
                best_pair, best_count = pair, count
            elif count == best_count and best_pair is not None and pair < best_pair:
                best_pair = pair
        assert best_pair is not None

        merged_id = next_id
        next_id += 1
        id_to_symbol[merged_id] = id_to_symbol[best_pair[0]] + id_to_symbol[best_pair[1]]
        merges.append((best_pair[0], best_pair[1], merged_id))

        updated: dict[tuple[int, ...], int] = {}
        for symbols, freq in word_freq.items():
            new_symbols = tuple(_apply_pair_merge(symbols, best_pair, merged_id))
            updated[new_symbols] = updated.get(new_symbols, 0) + freq
        word_freq = updated

    return char_to_id, merges


def _encode_single_pass(
    char_to_id: dict[str, int],
    merges: list[tuple[int, int, int]],
    text: str,
) -> list[int]:
    """BUG：只做一趟从左到右的扫描，遇到 merge 表里的 pair 就合并一次。

    正确做法是对 merges 按优先级顺序逐轮应用；这里把整张 merge 表压成一个
    字典，一次扫描就用完，既不会把新合并 token 与后续 pair 继续结合，
    pair 之间的优先级也完全丢失。
    """
    merge_table = {(left_id, right_id): merged_id for left_id, right_id, merged_id in merges}
    symbols: list[int] = [char_to_id[character] for character in text]
    out: list[int] = []
    index = 0
    size = len(symbols)
    while index < size:
        if index + 1 < size and (symbols[index], symbols[index + 1]) in merge_table:
            out.append(merge_table[(symbols[index], symbols[index + 1])])
            index += 2
        else:
            out.append(symbols[index])
            index += 1
    return out


def train_and_encode_bpe(corpus: list[str], num_merges: int, text: str) -> list[int]:
    """训练 BPE merge 表，并编码 text，返回 token id 列表。"""
    if not isinstance(text, str):
        raise TypeError(f"text 必须是 str，收到 {type(text).__name__}")
    if not isinstance(num_merges, int) or num_merges < 0:
        raise ValueError(f"num_merges 必须是 >= 0 的整数，收到 {num_merges!r}")
    word_list = [str(word) for word in corpus]

    char_to_id, merges = _train(word_list, num_merges)

    if not text:
        return []
    unknown = [character for character in text if character not in char_to_id]
    if unknown:
        raise ValueError(
            f"text 含训练语料中未出现的字符 {unknown[:5]!r}（共 {len(unknown)} 个），无法编码"
        )

    # BUG：用单趟贪心替换代替"按 merge 优先级逐轮重放"。
    return _encode_single_pass(char_to_id, merges, text)
