"""T0-03 · 静默 Bug 变体 2：统计相邻 pair 时跳过重叠窗口，连续相同字符漏计频次。

这是一份"看起来完全正确"的 BPE 实现：字母表分配、从 corpus 到 word 频次表、
每轮取最高频 pair、按优先级逐轮应用编码，全部与参考实现一致。只要语料里没有
连续相同的字符对，pair 频次统计就与参考实现完全相同，编码结果逐位一致，
不报错、不告警。

唯一缺陷在 _count_pairs：统计完一个 pair 后，若这两个相邻符号相同就 `index += 2`，
把"重叠窗口"也一起跳过了。后果：
  - 'aaa' 的 (a,a) 只计 1 次（正确应为 2 次：窗口 0-1 与 1-2）；
  - 'aaaa' 的 (a,a) 只计 2 次（正确应为 3 次：窗口 0-1、1-2、2-3）。
重复字符的频次被系统性低估后，最高频 pair 的排名可能改变，整张 merge 表随之偏移，
最终编码出的 token id 与标准 BPE 不同。

根因：BPE 的相邻 pair 统计是"每个相邻窗口各计一次"，重叠窗口不能被跳过。
"""

from __future__ import annotations


def _count_pairs(word_freq: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for symbols, freq in word_freq.items():
        size = len(symbols)
        index = 0
        while index + 1 < size:
            pair = (symbols[index], symbols[index + 1])
            counts[pair] = counts.get(pair, 0) + freq
            # BUG：两个符号相同时多跳一格，把下一个重叠窗口（index+1, index+2）漏掉了。
            index += 2 if symbols[index] == symbols[index + 1] else 1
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


def train_and_encode_bpe(corpus: list[str], num_merges: int, text: str) -> list[int]:
    """训练 BPE merge 表，并按 merge 优先级严格编码 text，返回 token id 列表。"""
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

    symbols: list[int] = [char_to_id[character] for character in text]
    for left_id, right_id, merged_id in merges:
        symbols = _apply_pair_merge(symbols, (left_id, right_id), merged_id)
    return symbols
