"""T0-03 · 官方参考实现：Byte-Pair Encoding (BPE) 词表训练与编码循环。

工业级设计要点
--------------
1. **训练 = 频次统计 + 每轮合并一个 pair**：
   - 初始字母表 = corpus 中出现过的所有字符，按 Unicode 码点升序分配 id（0..A-1）；
   - 每轮统计所有相邻 pair 的加权频次（word 频次），取频次最高者合并为新 token；
   - 频次并列时按 (left_id, right_id) 字典序升序确定，保证训练完全确定性；
   - 新 token 的 id 按合并轮次顺序追加（A, A+1, ...），merge 优先级 = 列表下标。
2. **相邻 pair 统计必须包含重叠窗口**：'aaa' 有 (a,a) 两个相邻窗口、'aaaa' 有三个，
   每个窗口只计一次；漏计重叠窗口会改变 pair 频次排名，进而改变整张 merge 表。
3. **合并应用是非重叠、从左到右**：'aaaa' 合并 (a,a) 得到两个新 token 而不是三个，
   训练与编码必须使用同一套合并语义。
4. **编码严格按 merge 优先级逐轮应用**：对 merge 表从头到尾，每一轮把当前序列中
   该 pair 的所有非重叠出现整体替换；这等价于"按训练顺序重放合并历史"，
   与"贪心最长匹配"或"一次从左到右替换所有可合并 pair"都不是同一件事。
5. 文本中出现训练语料没见过的字符时无法编码，抛 ValueError（真实分词器的 <unk>
   策略由词表层处理，本题不做静默替换，避免掩盖问题）。

语义速查
--------
    train_and_encode_bpe(corpus, num_merges, text) -> list[int]
      num_merges < 0 -> ValueError；== 0 -> 纯字符级编码
      num_merges 超过实际可合并 pair 数 -> 提前收敛，不报错
      text == "" -> []；text 含未登录字符 -> ValueError
"""

from __future__ import annotations


def _count_pairs(word_freq: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
    """统计相邻 pair 的加权频次：每个相邻窗口计一次（允许窗口相互重叠）。

    'a a a'  -> (a,a) 计 2 次（位置 0-1、1-2 两个窗口）
    'a a a a'-> (a,a) 计 3 次（位置 0-1、1-2、2-3 三个窗口）
    """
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
    """把序列中该 pair 的所有**非重叠**出现从左到右替换成 merged_id。

    'a a a a' 合并 (a,a) -> [merged, merged]（不是三个，也不是一个）。
    """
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
            index += 2  # 非重叠：合并后的两个符号不再参与本轮的同一 pair
        else:
            merged.append(symbols[index])
            index += 1
    return merged


def _train(
    corpus: list[str],
    num_merges: int,
) -> tuple[dict[str, int], list[tuple[int, int, int]]]:
    """训练 BPE：返回 (字符 -> id 映射, [(left_id, right_id, merged_id), ...])。

    merge 列表下标即 merge 优先级：下标越小优先级越高，编码时必须按此顺序重放。
    """
    alphabet = sorted({character for word in corpus for character in word})
    char_to_id = {character: index for index, character in enumerate(alphabet)}
    id_to_symbol = {index: character for index, character in enumerate(alphabet)}

    # 以整词为单位的频次表：同一个词只保留一条，(symbols, 频次)。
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
            break  # 已经没有可合并的 pair：提前收敛

        best_pair: tuple[int, int] | None = None
        best_count = -1
        for pair, count in counts.items():
            if best_count < 0 or count > best_count:
                best_pair, best_count = pair, count
            elif count == best_count and best_pair is not None and pair < best_pair:
                # 频次并列：按 (left_id, right_id) 字典序升序确定性打破平局。
                best_pair = pair
        assert best_pair is not None

        merged_id = next_id
        next_id += 1
        id_to_symbol[merged_id] = id_to_symbol[best_pair[0]] + id_to_symbol[best_pair[1]]
        merges.append((best_pair[0], best_pair[1], merged_id))

        # 把本轮合并应用到所有 word，得到下一轮的符号序列。
        updated: dict[tuple[int, ...], int] = {}
        for symbols, freq in word_freq.items():
            new_symbols = tuple(_apply_pair_merge(symbols, best_pair, merged_id))
            updated[new_symbols] = updated.get(new_symbols, 0) + freq
        word_freq = updated

    return char_to_id, merges


def train_and_encode_bpe(corpus: list[str], num_merges: int, text: str) -> list[int]:
    """训练 BPE merge 表，并按 merge 优先级严格编码 text，返回 token id 列表。

    参数：
        corpus:     训练语料，每个元素是一个单词/句子；重复出现的词按出现次数加权
        num_merges: 最多执行的合并轮数；必须 >= 0
        text:       待编码文本；必须全部由 corpus 中出现过的字符组成

    返回：
        list[int]：text 编码后的 token id 序列（可能包含训练新生成的合并 token id）
    """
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
    # 严格按 merge 优先级（训练轮次顺序）逐轮重放，而不是贪心最长匹配。
    for left_id, right_id, merged_id in merges:
        symbols = _apply_pair_merge(symbols, (left_id, right_id), merged_id)
    return symbols
