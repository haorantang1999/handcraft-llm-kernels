# T0-03 · 手写 Byte-Pair Encoding (BPE) 词表训练与编码循环 · 教学讲义

> 难度：Medium ｜ 限时：25 min ｜ 考点：频次统计、merge 优先级、确定性 tie-break、训练/编码一致性 ｜ 工程场景：LLM 分词器的词表训练与按优先级重放编码

## 0. 学习目标

- 能不看参考实现手写 BPE 训练循环：字母表分配、相邻 pair 加权计数（含重叠窗口）、确定性选 pair、非重叠替换、merge 表记录与提前收敛。
- 能严格区分「按 merge 优先级逐轮重放」与「单趟贪心合并」「最长匹配」，并用具体语料说明三者何时结果不同。
- 能手工完成 2~3 轮 BPE 训练与编码的完整推演，包括频次并列时按 `(left_id, right_id)` 字典序打破平局。
- 能说清 BPE 在真实分词器（GPT-2 / Qwen 的 byte-level BPE、SentencePiece）中的位置，以及 `O(M·N)` 朴素训练为何在生产规模不可行。

## 1. 题目在考什么

**考点定位。** BPE 看起来只是「找最高频的相邻对并合并」，但它有三个容易被忽略的层次：**第一，频次统计的语义**。相邻 pair 的窗口允许重叠——`'aaa'` 的两个窗口 `(0,1)` 与 `(1,2)` 都要各计一次；但应用合并时必须非重叠——`'aaaa'` 合并 `(a,a)` 只能得到两个新符号，不是三个。**统计允许重叠、替换禁止重叠**，记反任何一边都会让 merge 表从第一轮起偏移。**第二，merge 优先级的重放语义**。训练产出的 merge 列表下标就是优先级：编码时必须按训练顺序逐轮重放，而不是一趟扫描把所有 pair 同时替换；否则新生成的 token 无法与后续 merge 的邻居继续结合，优先级信息也丢了。**第三，确定性**。频次并列时必须用 `(left_id, right_id)` 的字典序显式打破平局，否则结果依赖字典插入顺序，训练与推理可能不一致。面试官爱问 BPE，是因为它同时考哈希表、序列替换、确定性算法，以及「训练与推理必须同分布」这一机器学习系统的基本功。

**与真实系统的对应。** 生产分词器可以分成几条路线：GPT-2 / GPT-4 的 tiktoken、Qwen 系列使用 **byte-level BPE**（基础字母表是 256 个字节，先做预分词，再在字节序列上学习 merge 规则，因此任意 UTF-8 文本都不会出现 `<unk>`）；LLaMA 早期用 SentencePiece（BPE 或 unigram 模型，带 byte fallback）；HuggingFace `tokenizers` 库提供 Rust 实现的高效 BPE 训练器与编码器。本题把预分词、正则、特殊 token、byte 编码全部省略，用「字符级 BPE + 未知字符抛 `ValueError`」的最小模型来暴露算法骨架：频率加权、merge 选择、非重叠替换、优先级重放。理解了这四件事，再去看 tiktoken / `tokenizers` 的源码，只是多了前缀正则、字节映射与增量数据结构。

**在 24 题体系中的位置。** 本题是 T0 第 3 题，属于「NLP / 分词基础」母题。前置：哈希表、列表替换、排序（无专门前置题）；后续衔接 **T2-01（多轮对话 SFT 的 Shift-Logits 交叉熵 Loss）**——那里吃进去的就是本题产出的 token id 与 `-100` 标签；**T1-05（ViT Patch Embedding 与 Pixel Shuffle）** 与 **T1-06（多模态 Projector）**——图像侧如何产生视觉 token、以及是离散 token 还是连续特征，决定了 embedding 矩阵怎么扩展；**T1-02（2D 视觉 RoPE）**——视觉 token 在序列中的位置索引由网格行主序给出，与文本 token 拼接时要设计位置编号。关联 **T0-01 / T0-02**：同为 Python 数据结构与确定性算法的训练。

## 2. 数学推导

**初始字母表。** 设语料 $\mathcal{C} = [w_0, w_1, \dots, w_{n-1}]$ 是字符串列表。字母表为所有出现过的字符按 Unicode 码点升序排列：

$$
A = \operatorname{sorted}\Bigl(\bigl\{c \mid c \in w,\; w \in \mathcal{C}\bigr\}\Bigr),\qquad \text{id}(c) = \operatorname{index}_A(c) \in \{0, \dots, |A|-1\}.
$$

每个非空词映射成符号序列 $\sigma(w) = (\text{id}(c_1), \dots, \text{id}(c_\ell))$，并以整词为单位聚合频次：$\text{freq}(\sigma) = \#\{w \in \mathcal{C} : \sigma(w) = \sigma\}$。注意重复词按出现次数加权，空串跳过。

**每轮 pair 计数。** 第 $r$ 轮（$r = 0, \dots, M-1$）对当前所有词的符号序列统计相邻窗口：

$$
\text{counts}[(u, v)] = \sum_{\sigma} \text{freq}(\sigma) \cdot \#\bigl\{i \in [0, |\sigma|-2] : \sigma_i = u,\; \sigma_{i+1} = v\bigr\}.
$$

关键是 $i$ 取遍**所有**合法起点，窗口可以重叠。例如 $\sigma = (a,a,a)$ 时 $(a,a)$ 被计 2 次（$i=0,1$）；$\sigma=(a,a,a,a)$ 时计 3 次（$i=0,1,2$）。

**选 pair。** 取频次最高者；并列时取 `(u, v)` 字典序最小者：

$$
\text{pair}^* = \arg\max_{(u,v)} \Bigl(\text{counts}[(u,v)],\; -(u,v)_{\text{lex}}\Bigr).
$$

也就是说先比频次，频次相同再比 `u` 的 id、再比 `v` 的 id，越小越优先。新 token id 按轮次递增：

$$
\text{new\_id}_r = |A| + r,\qquad \text{merges}[r] = (u^*, v^*, \text{new\_id}_r).
$$

**应用合并（非重叠、从左到右）。** 对每个词序列，用指针 $i$ 从左往右扫描：若 $\sigma_i = u^*, \sigma_{i+1} = v^*$，输出 $\text{new\_id}_r$ 并令 $i \leftarrow i+2$；否则输出 $\sigma_i$ 并令 $i \leftarrow i+1$。因此 `'aaaa'` 合并 `(a,a)` 得到两个新符号（窗口 `(0,1)` 与 `(2,3)`），而不是三个；合并后的符号在本轮不参与同一 pair 的再次匹配，但下一轮可以继续与邻居合并。

**编码。** 先把 `text` 逐字符映射为初始 id（出现字母表外的字符即抛 `ValueError`，不静默替换成 unk）；然后**严格按训练轮次顺序**重放：

$$
\sigma^{(0)} = (\text{id}(c) : c \in \text{text}),\qquad
\sigma^{(r+1)} = \operatorname{apply}\bigl(\sigma^{(r)},\; (u^*_r, v^*_r) \to \text{new\_id}_r\bigr).
$$

最终 $\sigma^{(M)}$ 就是返回的 token id 列表。每一步 `apply` 都是「全局、非重叠、从左到右」替换当前序列中该 pair 的所有出现。

**为什么必须按优先级重放？** BPE 的词表是合并历史的函数：第 $r$ 轮生成的 token 依赖前 $r-1$ 轮已经合并好的符号序列。编码端只有按同一顺序重放，才能保证同一段文本在训练语料里怎么切分、编码时就怎么切分（训练/推理同分布）。用 `corpus=['abc','abc','bc']` 演示：

- 字母表 `{a:0, b:1, c:2}`。初始 $\text{word\_freq}$：`(0,1,2): 2`、`(1,2): 1`。
- 第 1 轮 pair 频次：`(0,1)` 出现 2 次（两个 `abc`），`(1,2)` 出现 $2+1=3$ 次（两个 `abc` 各一次，`bc` 一次）→ 选 `(1,2)`，`merged_id = 3`。替换后 `abc → [0,3]`，`bc → [3]`，$\text{word\_freq} = \{(0,3):2,\; (3,):1\}$。
- 第 2 轮 pair 频次：`(0,3)` 出现 2 次 → 选 `(0,3)`，`merged_id = 4`。替换后 `[0,3] → [4]`。
- merges 表：`[(1,2,3), (0,3,4)]`。编码 `text='abc'`：`[0,1,2]` → 重放 `(1,2)` 得 `[0,3]` → 重放 `(0,3)` 得 `[4]`。**正确结果是长度 1 的 `[4]`**。
- 如果做「一趟扫描所有 merge」：`[0,1,2]` 从左到右，位置 0 的 `(0,1)` 不在表里，先输出 `0`；位置 1 的 `(1,2)` 在表里，输出 `3`，结束 → `[0,3]`（长度 2）。它没有让新生成的 `3` 再与左边的 `0` 结合，优先级信息被丢弃。

**手算例子 2：重叠计数与并列 tie-break（`degenerate_triple_run`）。** `corpus=['aaa','bab','bab']`，`num_merges=3`，`text='aaab'`。字母表 `{a:0, b:1}`，初始 $\text{word\_freq} = \{(0,0,0):1,\; (1,0,1):2\}$。正确实现逐轮如下：

| 轮次 | 当前 word_freq | pair 频次（正确，窗口可重叠） | 选中的 pair（频次并列按字典序） | 新 id | 合并后 word_freq |
|---|---|---|---|---|---|
| 1 | `{(0,0,0):1, (1,0,1):2}` | `(0,0):2`（来自 `aaa` 的两个窗口）；`(1,0):2`；`(0,1):2`（来自两个 `bab` 各一次） | 三者并列 2 → 字典序最小 `(0,0)` | 2 | `{(2,0):1, (1,0,1):2}` |
| 2 | `{(2,0):1, (1,0,1):2}` | `(1,0):2`，`(0,1):2`，`(2,0):1` | 并列 2 中字典序最小 `(0,1)` | 3 | `{(2,0):1, (1,3):2}` |
| 3 | `{(2,0):1, (1,3):2}` | `(1,3):2`，`(2,0):1` | `(1,3)` | 4 | `{(2,0):1, (4,):2}` |

merges 表为 `[(0,0,2), (0,1,3), (1,3,4)]`。编码 `'aaab'` → 初始 `[0,0,0,1]`：重放 `(0,0)` 得 `[2,0,1]`（窗口 0-1 合并，剩下的 0 与 1 保留）；重放 `(0,1)` 得 `[2,3]`；重放 `(1,3)` 无匹配 → 最终 `[2,3]`。

对照 `buggy_2`：它在 `_count_pairs` 里遇到相同符号就 `index += 2`，于是 `aaa` 的 `(0,0)` 只计 1 次。第 1 轮频次变成 `(0,0):1`、`(1,0):2`、`(0,1):2`，并列者变成 `(0,1)` 与 `(1,0)`，按字典序选 `(0,1)` → 新 id 2；随后第 2 轮 `(1,2):2`（新 token 2 与 b 相邻）合并为 id 3；第 3 轮 `(0,0):1` 合并为 id 4。merge 表变成 `[(0,1,2), (1,2,3), (0,0,4)]`。编码 `'aaab'`：`[0,0,0,1]` → 重放 `(0,1)` 得 `[0,0,2]` → 重放 `(1,2)` 无匹配 → 重放 `(0,0)` 得 `[4,2]`。**期望 `[2,3]`，实际 `[4,2]`**，整张 merge 表从第一轮就偏了。

**复杂度账本（复核 meta 数字）。** 设语料符号总量为 $N$（词频加权后的字符总数），合并轮数为 $M$，待编码文本长度为 $T$。

- 朴素训练：每轮一次全量统计 + 一次全量替换，共两次扫描，$O(M \cdot N)$。取 $N = 10^9$（约 1 GB 文本的字符量级）、$M = 32{,}000$：扫描量 $= 2 \times 10^9 \times 32{,}000 = 6.4 \times 10^{13}$ 次窗口操作。按单核 $10^9$ 次操作/s 的乐观吞吐（C/C++ 级别；纯 Python 会慢两个数量级）估算，需要 $6.4 \times 10^{13} / 10^9 = 64{,}000$ 秒 $\approx 17.8$ 小时，完全不可接受。
- 增量训练：首次扫描建 `pair -> 出现位置` 的倒排索引与频次表 $O(N)$；用最大堆（优先队列）取下一对 $O(\log(\#\text{pairs}))$；合并时只重建被合并位置附近常数个 pair 的计数，其余不变。总更新量近似 $O(N + M\log M)$ 再加局部更新；若每次合并平均触碰约 100 个局部窗口，$M=32{,}000$ 时约 $3.2 \times 10^6$ 次更新，与初始 $10^9$ 相比可忽略，总扫描量约 $1.00003 \times 10^9$，约 1 秒级（多线程再按核数分摊）。
- 编码：朴素按优先级逐轮重放是 $O(M \cdot T)$；$T = 4096$、$M = 32{,}000$ 时 $32{,}000 \times 4096 \approx 1.31 \times 10^8$ 次比较。生产实现把 merge 表编译成优先级 trie / 自动机，每个位置只需匹配到最长可行前缀并取 rank 最小者，约 $O(T \cdot L_{\max})$；若平均 token 串长度 $L_{\max} \le 4$，约 $4096 \times 4 \approx 1.6 \times 10^4$ 步，快约 $8000$ 倍。两者结果相同，但前者是教学实现，后者是推理默认实现。

## 3. 维度推演

本题是纯 Python 字符串算法，没有张量；「维度」是数据结构规模、id 空间与输入边界，须与 `meta.yaml` 的 `io_contract` 对齐：

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `corpus` | `list[str]`，长度任意（可为 0） | 单词长度任意；空串自动跳过；重复词按出现次数加权 |
| `num_merges` | 标量 `int` | $\ge 0$；$<0$ 抛 `ValueError`；超过实际可合并轮数时提前收敛、不报错 |
| `text` | `str` | 空串返回 `[]`；含训练语料未出现的字符时抛 `ValueError`（不静默替换 unk） |
| 返回 `token_ids` | `list[int]`，长度 $1 \le L \le \lvert\text{text}\rvert$（空文本为 0） | 字符 id 为 $0..\lvert A\rvert-1$；合并 token id 从 $\lvert A\rvert$ 起按轮次递增 |

**中间结构形状表**：

| 中间量 | 类型 / 形状 | 含义 |
|---|---|---|
| `alphabet` | `list[str]`，长度 $\lvert A\rvert$ | 字母表，按码点升序 |
| `char_to_id` | `dict[str, int]` | 字符 → 初始 id |
| `word_freq` | `dict[tuple[int, ...], int]` | 当前符号序列 → 加权频次；每轮合并后重建，不同词可能折叠到同一 tuple |
| `counts` | `dict[tuple[int, int], int]` | 相邻 pair → 加权频次；键数最多 $\lvert A\rvert^2$ 量级，实际远小于 |
| `merges` | `list[tuple[int, int, int]]`，长度 $M' \le \text{num\_merges}$ | `(left_id, right_id, merged_id)`；下标即优先级 |
| 编码中的 `symbols` | `list[int]`，长度从 $\lvert\text{text}\rvert$ 单调不增到 $\ge 1$ | 每轮重放后长度缩短，最短为 1 |

**常规规模走查**：`normal_aligned`（`corpus=['ab','ab','ba']`, 2 merges, `text='abab'`）：$|A|=2$，第 1 轮 `(0,1)` 频次 2 胜出 → id 2；第 2 轮 `(1,0)` 频次 1 → id 3；编码 `abab → [0,1,0,1] → [2,2] → [2,2]`，返回 `[2,2]`。`prime_shape`（`corpus=['ab']*26 + ['ba']*11`，2 merges，`text='ab'*18 + 'a'`，长度 37）：`(0,1)` 频次 26 胜出（id 2），`(1,0)` 频次 11 胜出（id 3）；文本编码为 18 个 `2` 加一个 `0`，即 `[2]*18 + [0]`，共 19 个 token。质数规模用来防止「按 2 的幂对齐」的偶然正确。

**退化规模走查**：

| 用例 | $\lvert A\rvert$ | 实际 merge 数 | 文本长度 | 输出 | 考察点 |
|---|---|---|---|---|---|
| `degenerate_merges_exceed`（`['ab','ab']`, 9 merges, `text='ab'`） | 2 | 1（第 2 轮无 pair，提前 `break`） | 2 | `[2]` | 提前收敛不报错 |
| `degenerate_priority_order`（`['abc','abc','bc']`, 2, `'abc'`） | 3 | 2 | 3 | `[4]` | 优先级重放，非单趟贪心 |
| `degenerate_triple_run`（`['aaa','bab','bab']`, 3, `'aaab'`） | 2 | 3 | 4 | `[2,3]` | 重叠窗口计数 + 字典序 tie-break |
| `degenerate_zero_merges`（`['ab','ab']`, 0, `'aba'`） | 2 | 0 | 3 | `[0,1,0]` | 纯字符级编码 |
| `noncontiguous_interleaved`（`['ab','ba']*8`, 1, `'baabab'`） | 2 | 1 | 6 | `[1,0,2,2]` | 语料顺序交错、`(0,1)` 与 `(1,0)` 并列 8:8 时字典序取胜 |

**关于「非连续」的含义**：`noncontiguous_interleaved` 的语料按 `'ab','ba','ab','ba',...` 交错给出、文本也是交错模式。它要验证的是：**语料顺序不应影响结果**——频次是加权聚合的，并列又由显式的 `(left_id, right_id)` 字典序决定，而不是「按首次出现顺序」或「按插入顺序」。因此把语料打乱、交错或排序，得到的 merge 表必须完全相同。这与 T1 里张量 transpose 后的非连续是两回事，本题没有 `.contiguous()` / `.view()` 的问题。

**确定性细节**：`word_freq` 的插入顺序会随语料顺序变化，`counts.items()` 的迭代顺序也随之变化；但选 pair 时用「严格 `>` 更新 + 频次相等时 `pair < best_pair` 才更新」，最终 `best_pair` 是「频次最大、且字典序最小」的唯一元素，与迭代顺序无关。这是隐藏但关键的确定性保障。

## 4. 参考实现逐段精讲

reference 共 156 行，结构为：`_count_pairs` → `_apply_pair_merge` → `_train` → `train_and_encode_bpe`。

**① `_count_pairs`（`reference.py:31-43`）。**

```python
for symbols, freq in word_freq.items():
    size = len(symbols)
    for index in range(size - 1):
        pair = (symbols[index], symbols[index + 1])
        counts[pair] = counts.get(pair, 0) + freq
```

`range(size - 1)` 让 `index` 取遍 `0 .. size-2`，**每个相邻窗口都计一次、不跳重叠**；`+ freq` 实现词频加权。docstring 明确给出 `'a a a' -> (a,a) 计 2 次`、`'a a a a' -> 计 3 次`。若像 `buggy_2` 那样在相同符号时多跳一格，单靠读代码很难发现，但在 `aaa` 这种连续重复串上会系统性低估。

**② `_apply_pair_merge`（`reference.py:46-70`）。**

```python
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
```

三个边界条件缺一不可：`index + 1 < size` 防止访问 `symbols[index+1]` 越界；匹配成功后 `index += 2` 实现「非重叠」，合并出的新符号本轮不再参与同一 pair 的再次匹配；不匹配则原样拷贝并前进 1。`'a a a a'` 合并 `(a,a)` 时：`i=0` 匹配 → 输出 `merged`，`i=2`；`i=2` 再匹配 → 输出 `merged`，`i=4` 结束，结果 `[merged, merged]`；而 `'a a a'` 是 `[merged, a]`。函数既接受 tuple 也接受 list（类型标注为 `tuple[int, ...] | list[int]`），因为训练时传入 tuple，编码时传入 list。

**③ `_train`（`reference.py:73-122`）。**

- 字母表与 id：`alphabet = sorted({character for word in corpus for character in word})`；`char_to_id` 与 `id_to_symbol` 各建一份（`reference.py:81-83`）。`id_to_symbol` 会随合并更新为合并后的字符串，但只用于调试可读性，不参与编码结果——最终返回的是 `(char_to_id, merges)`。
- 整词频次表（`reference.py:86-91`）：跳过空串；把每个词映射为 id tuple；`word_freq[symbols] = word_freq.get(symbols, 0) + 1`。**整词为单位**而不是逐句/逐字符，这是 BPE 的标准做法（同词只统计一次、按频次加权）。
- 主循环（`reference.py:95-120`）：每轮先 `_count_pairs`；`if not counts: break` 处理「已没有可合并 pair」的提前收敛（例如所有词都只剩一个符号，或语料为空）。选 pair 时：

```python
best_pair, best_count = None, -1
for pair, count in counts.items():
    if best_count < 0 or count > best_count:
        best_pair, best_count = pair, count
    elif count == best_count and best_pair is not None and pair < best_pair:
        best_pair = pair
```

`pair < best_pair` 是 Python 元组的字典序比较，正好实现「按 `(left_id, right_id)` 升序打破平局」。`assert best_pair is not None` 保证 `counts` 非空时一定选出了 pair。

- 记录与替换（`reference.py:110-120`）：`merged_id = next_id; next_id += 1`；维护 `id_to_symbol[merged_id]`；`merges.append((best_pair[0], best_pair[1], merged_id))`；然后**对所有 word 重新应用合并并重建 word_freq**：

```python
updated: dict[tuple[int, ...], int] = {}
for symbols, freq in word_freq.items():
    new_symbols = tuple(_apply_pair_merge(symbols, best_pair, merged_id))
    updated[new_symbols] = updated.get(new_symbols, 0) + freq
word_freq = updated
```

这里「不同词合并后可能变成同一个符号序列」必须把频次相加（`updated.get(new_symbols, 0) + freq`），否则后续 pair 频次会被低估。`for _round in range(num_merges)` 保证最多跑 $M$ 轮；若提前没有 pair，就 `break`。

**④ `train_and_encode_bpe`（`reference.py:125-156`）。**

- 入参校验（`reference.py:136-139`）：`text` 必须 `str`，否则 `TypeError`；`num_merges` 必须是非负 `int`，否则 `ValueError`（注意 Python 中 `bool` 是 `int` 子类，`True` 会通过检查并等价于 1，这是语言特性，不是题目要求）。
- `word_list = [str(word) for word in corpus]`（`reference.py:140`）：语料里的元素统一转成字符串，避免非 str 元素让 `for character in word` 行为异常；调用方传 `list[str]` 时这是无操作。
- 训练（`reference.py:142`）：`char_to_id, merges = _train(word_list, num_merges)`。注意即使 `text == ""`，训练也会先执行——结果为空列表，但训练本身不会报错。
- 空文本与未知字符（`reference.py:144-150`）：`if not text: return []`；随后列出所有不在 `char_to_id` 中的字符，非空则抛 `ValueError`，错误信息里带上前 5 个未知字符与总数，便于定位。
- 编码重放（`reference.py:152-156`）：

```python
symbols = [char_to_id[character] for character in text]
for left_id, right_id, merged_id in merges:
    symbols = _apply_pair_merge(symbols, (left_id, right_id), merged_id)
return symbols
```

这是「按 merge 优先级逐轮重放」的字面实现：外层遍历 `merges`（下标即优先级），内层一次性替换当前序列中该 pair 的所有非重叠出现。

**不变量 / 检查点：**

1. **id 空间**：`merges` 的 `merged_id` 严格按 `|A|, |A|+1, ...` 递增且不重复，长度 $M' \le \text{num\_merges}$；输出中每个 id 落在 `[0, |A| + len(merges))` 内。
2. **每轮频次可复算**：对当前 `word_freq` 独立重算每个窗口（不跳过重叠）应等于当轮 `counts`；训练结束后重放 merges 到每个训练词上，应得到最终 `word_freq` 里的符号序列（训练/编码一致性）。
3. **非重叠与单调性**：编码过程中 `len(symbols)` 单调不增；每个合并 token 恰好消耗其对应的两个符号；最终长度 $\ge 1$（非空文本）。
4. **确定性**：同一语料无论顺序如何打乱，`char_to_id` 与 `merges` 完全相同（`char_to_id` 按码点排序，`merges` 的并列按字典序）。
5. **边界**：`num_merges=0` 时 `merges=[]`，输出就是纯字符 id；`text=''` 输出 `[]`；未知字符与 `num_merges<0` 抛 `ValueError`。

## 5. 静默 Bug 复盘

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | 编码阶段把 merge 表压成 `{(u,v): new_id}` 字典，单趟从左到右替换；新生成的合并 token 不能参与后续 merge，且靠左的低优先级 pair 可能抢先合并；破坏「按优先级重放」 | 文本需要多轮链式合并（如 `(b,c)` 之后 `(a,bc)`），或需要优先级决定先后 | `degenerate_priority_order`（`['abc','abc','bc']`, 2, `'abc'`） | `SHAPE_ERROR`（输出结构不匹配：期望长度 1 的 `[4]`，实际长度 2 的 `[0,3]`） | 把 `_encode_single_pass` 换成 `for left, right, merged in merges: symbols = _apply_pair_merge(symbols, (left,right), merged)` |
| `buggy_2.py` | `_count_pairs` 在相邻两符号相同时 `index += 2`，跳过重叠窗口，连续重复字符的 pair 频次被系统性低估 | 语料中存在连续相同字符（如 `aaa`、`aaaa`），且该 pair 要与其他 pair 竞争最高频 | `degenerate_triple_run`（`['aaa','bab','bab']`, 3, `'aaab'`） | `NUMERICAL_FAIL`：期望 `[2,3]`，实际 `[4,2]` | 把 `_count_pairs` 改成对 `range(size - 1)` 每个窗口各计一次 |

**为什么它们是「静默」的。**

- `buggy_1`：返回的每个 id 都合法、长度也在 $1..|\text{text}|$ 范围内，不抛异常。只要文本不涉及「合并出的 token 再与后续规则结合」或「靠左低优先级 pair 抢跑」，单趟扫描与优先级重放结果一致：`normal_aligned`（`'abab'` 只用到第一轮 merge）、`prime_shape`、`degenerate_merges_exceed`、`degenerate_triple_run`（后面会解释为何巧合通过）、`degenerate_zero_merges`、`noncontiguous_interleaved` 全部通过；只有 `degenerate_priority_order` 暴露。注意 `test_encoding_follows_merge_priority_not_greedy` 里第二条断言 `text='bc' → [3]` 在 `buggy_1` 下也通过（`bc` 本身是单个 pair，单趟扫描恰好正确），真正击穿它的是 `'abc' → [4]` 的链式合并。
- `buggy_2`：语料中没有相邻相同符号时（如 `ab`、`ba`、`abc`、`bc`），`symbols[index] != symbols[index+1]` 恒真，`index += 1` 与正确实现完全等价，所以 `normal_aligned`、`prime_shape`、`degenerate_merges_exceed`、`degenerate_priority_order`、`degenerate_zero_merges`、`noncontiguous_interleaved` 全部通过。特别地，`['aaaa']` 这种「只有一个 pair 类型」的语料也不会暴露：虽然 `(a,a)` 被低估（3 次记成 2 次），但它是唯一候选，argmax 不变，`test_three_char_run_full_merge_chain` 仍通过。真正暴露它的是 `triple_run`：`(a,a)` 的真实频次 2 与 `(a,b)`、`(b,a)` 的频次 2 并列，靠字典序 `(a,a)` 才能胜出；低估成 1 后就让位给 `(a,b)`，整张 merge 表偏移。pytest 里的 `test_overlapping_pairs_are_counted_once_per_window`（`['aaa','bab','bab']`, 1 merge, `'aaa'` 期望 `[2,0]`，buggy_2 得 `[0,0,0]`）也会直接抓住它。

**修复的 diff 级说明。**

- `buggy_1`：删掉 `_encode_single_pass`，把 `train_and_encode_bpe` 末尾改成：

```python
symbols = [char_to_id[character] for character in text]
for left_id, right_id, merged_id in merges:
    symbols = _apply_pair_merge(symbols, (left_id, right_id), merged_id)
return symbols
```

- `buggy_2`：把 `_count_pairs` 的 `while` 循环改成：

```python
for index in range(size - 1):
    pair = (symbols[index], symbols[index + 1])
    counts[pair] = counts.get(pair, 0) + freq
```

**测试套件如何抓住它们。** `CASE_SPECS` 的 `degenerate_priority_order` 与 `degenerate_triple_run` 是定向用例；pytest 里还有手算期望值的独立测试：`test_overlapping_pairs_are_counted_once_per_window`、`test_three_char_run_full_merge_chain`、`test_encoding_follows_merge_priority_not_greedy`、`test_zero_merges_is_char_level_encoding`、`test_num_merges_beyond_available_pairs_converges`、`test_duplicate_word_frequency_is_weighted`、`test_empty_text_and_unknown_character`。其中 `test_num_merges_beyond_available_pairs_converges` 用 `['ab','ab']`、9 merges、`'abab'` 期望 `[2,2]`，同时验证提前收敛与「一个 merge 在多次出现上的全局替换」。

## 6. 面试防伪追问

### 追问 1（meta）：多模态大模型接入离散图像 Tokenizer（VQ-VAE tokens）时，为什么只需扩展 Embedding 矩阵而无需改动 BPE 合并逻辑？

**回答。** 因为文本分词与图像离散化是两条完全独立的 token 生产流水线，只在「token id → Embedding 行向量」这一层汇合：文本侧 BPE 在字符/字节符号序列上学习合并规则，产出的 id 落在文本词表 $[0, V_{\text{text}})$；图像侧 ViT/CNN 特征经 VQ-VAE codebook 最近邻量化，直接得到 codebook 下标 $[0, V_{\text{codebook}})$，这是「查表」而不是「合并」，输入里根本不存在相邻 pair 的统计与合并语义；多模态模型只需把 Embedding 矩阵从 $V_{\text{text}}$ 扩到 $V_{\text{text}} + V_{\text{codebook}}$，图像 codebook 下标整体平移 $V_{\text{text}}$ 后直接查表；BPE 的 merge 表只作用于文本分支，完全不需要感知图像 token 的存在。反向生成时，文本头输出限制在文本 token 区间做 BPE detokenize，图像头输出走 codebook 解码，二者由模态标记/特殊 token 切换。

**必须纠正 meta 的一个具体归属。** meta 的 `calculation` 说「以 Qwen2.5-VL 量级为例……新增 $V_{\text{codebook}} = 8192$ 个视觉 token」，这并不符合 Qwen2-VL / Qwen2.5-VL 的实际架构：它们走的是**连续视觉特征**路线——ViT 输出经 MLP merger 压缩后直接投影到 LLM 的 hidden 空间（Qwen2.5-VL-7B 的 `out_hidden_size = 3584`），作为视觉 token 的连续嵌入参与注意力，而不是离散 codebook 下标；因此它们不需要为视觉 token 扩展 Embedding 行数（词表里新增的是 `vision_start/end`、`image_pad`、`video_pad` 等特殊 token，Qwen2.5-VL 配置里为 151652~151656 号）。「扩展 Embedding 矩阵」的典型代表是 **Chameleon** 这类离散视觉 token 方案：其 VQ-VAE 把 512×512 图像编码为 1024 个 token、codebook 大小为 8,192，词表 65,536 中包含这 8,192 个图像 token，图像 token 确实是词表里的离散 id。把这两条技术路线分开说，才是准确的工程图景：**离散 token → 扩词表 + 扩 Embedding；连续特征 → 投影进 hidden 空间，不动词表**。

**数字核算（同时修正 hidden 口径）。** meta 用「$V_{\text{text}} = 152{,}064$、hidden $= 4096$、FP16」作量级示例，但 Qwen2.5-VL-7B 的实际配置是 `hidden_size = 3584`（`intermediate_size = 18944`、28 层、28 个 q head / 4 个 kv head、`vocab_size = 152064`、`rope_theta = 1e6`）；4096 更接近 LLaMA-2/3 8B 的 hidden。按 4096 的示意口径：原 Embedding $= 152{,}064 \times 4096 \times 2\,B = 1{,}245{,}708{,}288\,B \approx 1.246\,GB$（十进制，约 1.16 GiB）；按 8192 扩展增量 $= 8{,}192 \times 4096 \times 2\,B = 67{,}108{,}864\,B \approx 67.1\,MB$，占 $8192/152064 \approx 5.39\%$。若按 Qwen2.5-VL-7B 真实的 3584：原 Embedding $= 152{,}064 \times 3584 \times 2\,B = 1{,}089{,}994{,}752\,B \approx 1.090\,GB$；8192 行增量 $= 8{,}192 \times 3584 \times 2\,B = 58{,}720{,}256\,B \approx 58.7\,MB$；占比仍是 $8192/152064 \approx 5.39\%$ 不变。无论哪种口径，merge 表（32k merges）不变；若反过来把图像 token 塞进 BPE 训练语料，既在数学上无意义（codebook 下标之间不存在「相邻 pair」的语义），又会污染 merge 的频次统计。

### 追问 2（meta）：BPE 训练的天真 $O(M \cdot N)$ 实现为什么在生产规模跑不动？HF `tokenizers` / SentencePiece 怎么做增量优化？

**回答。** 天真实现每轮都要重新统计所有相邻 pair 的频次、再重新合并，复杂度 $O(M \cdot N)$，$N$ 是语料符号总量、$M$ 是 merge 次数，并且每轮重建 $O(N)$ 的 pair 表。生产实现的优化是：① 首次扫描建立 `pair -> 出现位置` 的倒排索引与频次表，$O(N)$；② 用最大堆 / 优先队列按频次取下一对，$O(\log(\#\text{pairs}))$；③ 合并时只重建「被合并位置附近」的 pair 计数（最多常数个位置），其余 pair 频次不变，总更新量近似 $O(N + M\log M)$；④ 多线程按语料分片统计后合并计数，最后单线程按确定性规则串行化 merge 顺序；⑤ 编码侧把 merge 表编译成优先级 trie / 自动机，$O(T \cdot L_{\max})$ 完成编码。`HuggingFace tokenizers` 的 BPE trainer 与 SentencePiece 的 BPE 模型都采用上述「增量 pair 计数 + 优先队列」思路；此外 HF 的 trainer 支持 `dropout`、`byte_fallback`、`continuing_subword_prefix` 等训练选项，但核心仍是增量维护。

**数字核算（复核 meta）。** $N = 10^9$ 字符、$M = 32{,}000$：

- 天真实现：每轮 2 次全量扫描，$2 \times 10^9 \times 32{,}000 = 6.4 \times 10^{13}$ 次窗口操作；按 $10^9$ 次/s 估约 $64{,}000$ 秒 $\approx 17.8$ 小时（单核、乐观吞吐）。
- 增量实现：初始全量扫描 $10^9$ 次 + 每次合并约 100 次局部更新 $\times 32{,}000 = 3.2 \times 10^6$，合计约 $1.00003 \times 10^9$ 次，约 1 秒级（多线程再除以核数）。
- 编码：$T = 4096$、$M = 32{,}000$ 时，朴素逐轮重放 $32{,}000 \times 4096 \approx 1.31 \times 10^8$ 次比较；trie 版 $4096 \times 4 \approx 1.6 \times 10^4$ 步，快约 8000 倍。两者数学结果相同；trie 版的关键是把 merge 列表的优先级编码进节点 rank，匹配时选 rank 最小的候选。

### 追问 3（meta）：为什么编码必须严格按 merge 优先级逐轮应用？改成「贪心最长匹配」或「一趟扫描合并所有 pair」会怎样？

**回答。** BPE 的词表是「合并历史」的函数：第 $r$ 轮合并出的 token 依赖前 $r-1$ 轮已经合并好的符号序列，因此编码端必须按同一顺序重放这 $M$ 条合并规则，才能保证与训练语料上的切分一致（训练/推理同分布）。一趟扫描同时套用所有 merge 规则：合并出的 token 不会与后续规则结合，且靠左的低优先级 pair 会抢先合并、破坏高优先级 pair 的出现；贪心最长匹配只保留 merge 生成的 token 字符串，丢失了「谁能先合并」的优先级，会把 `(a, bc)` 这种只有在 `bc` 先合并后才存在的 token 提前匹配掉。正确实现等价于依次执行 `merges[i]` 的全局非重叠替换；工程上用优先级 trie 加速时，每个节点携带 merge rank，匹配时选择 rank 最小的候选。

**数字核算。** 例：`corpus=['abc','abc','bc']`，训练得 `merges = [(1,2,3), (0,3,4)]`（即先 `(b,c)->3`，再 `(a,3)->4`）。优先级算法：`'abc' → [0,1,2] → [0,3] → [4]`；单趟扫描：`'abc'` 只命中 `(b,c)`，得 `[0,3]`（长度 2 而非 1）。若 $M = 32{,}000$ 条 merge、平均 token 串长度 $\le 4$，则 trie 深度 $\le 4$，编码 4096 token 文本最多 $4096 \times 4 \approx 1.6 \times 10^4$ 步；而「按优先级逐轮扫描」需要 $32{,}000$ 轮 × 至多 $4096$ 符号 $\approx 1.31 \times 10^8$ 步。两者结果一致，但前者才是生产推理的默认实现。

### 进阶追问（meta 之外）：字符级 BPE 与 byte-level BPE 有什么区别？为什么 GPT-2 / Qwen 选择 byte-level？

**回答。** 本题实现的是**字符级 BPE**：字母表是语料中出现过的 Unicode 字符，未见过的字符直接抛 `ValueError`。真实的多语言大模型几乎都改用 **byte-level BPE**：先把文本按 UTF-8 编码成字节序列，基础字母表固定为 256 个字节值，再在字节序列上学习 merge 规则；预分词（正则切分）决定哪些片段内部允许合并，最后映射回字节串解码。原因有三：① **字母表大小可控且封闭**：Unicode 码点超过 15 万个，字符级字母表会随语料无限膨胀；byte-level 的基础字母表恒为 256，永远不会遇到 `<unk>`（任何 UTF-8 文本都能编码，剩下无法表示的极少情况用 byte fallback/特殊 token 处理）。② **多语言与 emoji 统一处理**：一个常用汉字 UTF-8 占 3 字节，一个 emoji 占 4 字节；字符级模型要为每个字符单独分配 id 并依赖语料覆盖，byte-level 则通过合并学习常见多字节序列，未登录字符也能拆成字节序列表示。③ **与训练目标一致**：BPE 的合并对象从「字符对」变成「字节对」，模型依然只看到 token id 序列。代价是同一段中文文本在字节级基础序列上更长（3 字节/字），需要更多 merge 才能压缩到接近字符级长度；词表大小（如 Qwen 的 15 万级）就是压缩率与 embedding 参数量之间的权衡。若把本题改成 byte-level，只需：字母表固定 256、`text` 编码为 `bytes` 后逐字节映射、去掉「未知字符」分支，其余训练/编码逻辑完全不变。

## 7. 常见误区与边界清单

1. **重叠窗口不计数 / 计数成非重叠**：`'aaa'` 的 `(a,a)` 必须计 2 次、`'aaaa'` 计 3 次；若用 `range(0, size-1, 2)` 或像 `buggy_2` 那样在相同符号时多跳一格，就会低估频次、改变 argmax。正确写法是 `for index in range(size - 1)` 每个窗口各计一次。
2. **合并应用写成允许重叠**：`_apply_pair_merge` 匹配后必须 `index += 2`；若写成 `index += 1`，`'aaa'` 会输出 `[merged, merged, original]`（长度 3）而不是 `[merged, original]`（长度 2）。统计允许重叠、替换必须非重叠，二者不要混淆。
3. **编码用单趟贪心代替优先级重放**：`buggy_1` 的写法在只有单轮 merge 或 pair 互不链式组合时结果正确，一旦出现 `(b,c)` 后再 `(a,bc)` 的链式合并就错（`'abc'` 应得 `[4]` 却得 `[0,3]`）。正确做法是外层按 `merges` 顺序、内层做全局非重叠替换。
4. **贪婪最长匹配**：只保留 merge 生成的 token 字符串、按最长匹配切分，会丢失「谁能先合并」的优先级，把只有在某个 pair 先合并后才存在的 token 提前匹配；这是与 BPE 优先级语义不同的另一套算法，不能混用。
5. **并列频次没有确定性 tie-break**：如果选最高频 pair 时依赖字典插入顺序（或 `max()` 的「先到先得」），语料顺序一变、结果就变。正确做法是频次相等时按 `(left_id, right_id)` 字典序升序；`noncontiguous_interleaved` 用 `(0,1)` 与 `(1,0)` 各 8 次的并列专门验证这一点。
6. **`num_merges` 的两个边界**：`num_merges=0` 时循环 `range(0)` 不执行、`merges=[]`，编码应直接返回字符 id（`'aba' → [0,1,0]`，`degenerate_zero_merges`）；`num_merges` 大于实际可合并轮数时必须 `if not counts: break` 提前收敛，不能死循环、也不能因为「凑不够 M 轮」报错（`degenerate_merges_exceed`：9 merges 实际只 1 轮；`test_num_merges_beyond_available_pairs_converges`）。注意 `['ab','ab']` 合并一次后只剩单符号，第 2 轮 counts 为空。
7. **空文本与未知字符**：`text=''` 返回 `[]`；`text` 含语料未出现的字符必须抛 `ValueError`（不静默替换 `unk`、不忽略该字符）；`num_merges < 0` 抛 `ValueError`。`test_empty_text_and_unknown_character` 覆盖。注意 `corpus=[]` 且 `text='a'` 时字母表为空，任何字符都是未知字符 → `ValueError`。
8. **空词与重复词**：`corpus` 中的空串要跳过（否则会产生空符号序列，不贡献 pair）；重复词按出现次数加权（`['ab','ab','ba']` 中 `(a,b)=2 > (b,a)=1`）；合并后不同词可能折叠成同一符号序列，频次必须累加，否则后续统计错误。
9. **merge 表的 id 与优先级**：新 id 从 $|A|$ 起按轮次连续递增；`merges` 的下标就是优先级，不能按 id 大小或 pair 字典序重排。训练与编码必须共用同一套「非重叠、从左到右」的替换语义。
10. **性能陷阱与禁用库**：朴素训练每轮重建 pair 表是 $O(M \cdot N)$，生产规模下不可接受；朴素编码是 $O(M \cdot T)$。手写实现可以先保证正确性，但面试追问一定要能说出「倒排索引 + 最大堆 + 局部更新」和「优先级 trie」两条优化路线。另外 `tiktoken` / `tokenizers` / `transformers` 在 `banned_calls` 里，Gate 1 会拦截，不要用现成分词器「借」训练或编码。

## 8. 延伸与关联

- **关联题目**：**T2-01（多轮对话 SFT 的 Shift-Logits 交叉熵）**——本题产出的 token id 就是 SFT 的输入与标签来源，mask 掉 pad / 非 assistant 位置的逻辑与 tokenizer 的拼接方式直接相关；**T1-05（ViT Patch Embedding 与 Pixel Shuffle）**——图像 patch 如何变成视觉 token；**T1-06（多模态 Projector）**——视觉特征以连续投影还是离散 token 进入 LLM，与本题及追问 1 的两条路线对应；**T1-02（2D 视觉 RoPE）**——视觉 token 与文本 token 拼接时的位置编号；**T0-02（流式 Top-K）**——同为「对 id 序列做确定性筛选」的纯 Python 算法题。
- **论文 / 文档 / 源码**：Sennrich、Haddow、Birch，*Neural Machine Translation of Rare Words with Subword Units*（ACL 2016，BPE 用于 NMT 的奠基论文）；Radford 等，*Language Models are Unsupervised Multitask Learners*（GPT-2，2019，byte-level BPE）；Kudo & Richardson，*SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*（EMNLP 2018）；HuggingFace `tokenizers` 文档中的 BPE 模型与 BPE Trainer；OpenAI `tiktoken` 仓库说明；Chameleon 论文 *Chameleon: Mixed-Modal Early-Fusion Foundation Models*（Meta，2024，VQ-VAE codebook 8192 与图像 token 扩词表）；Qwen2-VL 论文（连续视觉特征 + MLP merger + M-RoPE）。
- **下一题怎么学**：合上讲义先手写「`_count_pairs` + `_apply_pair_merge` + `_train`」三个函数，重点用 `aaa`、`aaab`、`abc` 三个输入自测；然后把 `test_suite` 里的 `degenerate_triple_run` 与 `degenerate_priority_order` 各手推一遍，确认能独立从 pair 频次表推到最终 token id。之后去做 **T2-01**，把 token id 真正接到 SFT 的 shift-logits 交叉熵里，形成「分词 → 序列 → loss」的完整链路。

## 9. 自测题

**Q1（数值核算）** `corpus=['aba','aba','ba']`，`num_merges=2`，`text='aba'`。写出字母表、两轮 merge 的 pair 频次与选中的 pair、新 id，以及最终编码结果。如果改用 `buggy_1` 的单趟扫描，结果是什么？

**Q2（找错题）** 某同学把 `_apply_pair_merge` 写成了下面这样（其余部分与参考实现相同）：

```python
while index < size:
    if index + 1 < size and symbols[index] == left_id and symbols[index + 1] == right_id:
        merged.append(merged_id)
        index += 1          # 只看这一行
    else:
        merged.append(symbols[index])
        index += 1
```

`train_and_encode_bpe(['aaa'], 1, 'aaa')` 会返回什么？正确结果是什么？为什么？

**Q3（数值核算）** 语料符号总量 $N = 10^9$、merge 轮数 $M = 32{,}000$。按「每轮两次全量扫描、单核 $10^9$ 次操作/s」估算朴素训练需要多少小时？若增量实现初始扫描 $10^9$ 次、每次合并平均 100 次局部更新，总操作量约多少？编码 $T=4096$ 时，朴素逐轮重放与 trie 版（每 token 匹配 4 步）各多少步？

**Q4（设计取舍）** 题目实现是字符级 BPE，遇到语料外字符会抛 `ValueError`。如果要把生产分词器改成 byte-level BPE，需要改动哪些部分？这样做解决了什么问题、又付出了什么代价？

<details>
<summary>参考答案与解析</summary>

**Q1.** 字母表 `{a:0, b:1}`。初始 `word_freq = {(0,1,0):2, (1,0):1}`。第 1 轮 pair 频次：`(0,1)` 来自两个 `aba` 各一次 = 2；`(1,0)` 来自两个 `aba` 的窗口 `(1,2)` = 2，加上 `ba` 一次 = 1，合计 3。所以第 1 轮选 `(1,0)`，新 id 为 2。替换后：`aba → [0,2]`（两个），`ba → [2]`；`word_freq = {(0,2):2, (2,):1}`。第 2 轮频次：只有 `(0,2)` 出现 2 次 → 选 `(0,2)`，新 id 为 3；替换后 `[0,2] → [3]`。merges 表 `[(1,0,2), (0,2,3)]`。编码 `'aba'`：`[0,1,0]` → 重放 `(1,0)` 得 `[0,2]` → 重放 `(0,2)` 得 `[3]`，最终 `[3]`。若用 `buggy_1` 单趟扫描：merge 字典 `{(1,0):2, (0,2):3}`；从 `[0,1,0]` 左端开始，位置 0 的 `(0,1)` 不在表里 → 输出 `0`、前进 1；位置 1 的 `(1,0)` 在表里 → 输出 `2`、前进 2；结束得 `[0,2]`（长度 2），与正确结果 `[3]` 不同，且丢失了第 2 轮合并。

**Q2.** 返回 `[1, 1, 0]`（若训练阶段也用同一个错误函数，第 1 轮 word_freq 会被替换成 `(1,1,0)`，但本题只跑 1 轮，`merges=[(0,0,1)]`；编码 `'aaa'` 时按错误替换得 `[1,1,0]`）；正确结果是 `[1, 0]`（`corpus=['aaa']` 时字母表只有 `{a:0}`，首轮合并 `(a,a)` 生成 id 1，`'aaa'` 非重叠替换为 `[1, 0]`）。原因：匹配成功后 `index += 1` 只前进一格，下一轮循环会在位置 1 再次把 `(symbols[1], symbols[2]) = (0,0)` 匹配成合并 token，相当于让重叠窗口 `(0,1)` 与 `(1,2)` 都参与了替换，既重复消费了中间符号，也违反了「非重叠、从左到右」的替换语义。正确写法是 `index += 2`。这类 bug 在训练阶段还会连带污染 `word_freq`，比编码阶段单独出错更隐蔽。

**Q3.** 朴素训练：$2 \times 10^9 \times 32{,}000 = 6.4 \times 10^{13}$ 次窗口操作；除以 $10^9$ 次/s 得 $64{,}000$ 秒 $= 64{,}000 / 3600 \approx 17.8$ 小时。增量实现：$10^9 + 32{,}000 \times 100 = 1{,}000{,}000{,}000 + 3{,}200{,}000 = 1.000032 \times 10^9$ 次，约 1 秒级（单核、$10^9$ op/s 的乐观口径）。编码：朴素 $32{,}000 \times 4096 = 131{,}072{,}000 \approx 1.31 \times 10^8$ 步；trie 版 $4096 \times 4 = 16{,}384 \approx 1.6 \times 10^4$ 步；比值约 $8000$ 倍。注意 $10^9$ op/s 是 C/C++ 级别乐观估计，纯 Python 逐字符循环会慢两个数量级；指数级差距来自「每轮全量重扫」与「只更新局部」的算法差异，而不是常数。

**Q4.** 改动点：① 字母表不再从语料字符收集，而是固定 256 个字节值（通常再叠加特殊 token）；② 训练前先把 `corpus` 中每个词按 UTF-8 编码成 `bytes`，词序列用字节 id 表示；③ 编码时先把 `text` 编码成 `bytes` 再映射为初始 id，去掉「未知字符抛 `ValueError`」分支（任何 UTF-8 文本都可编码）；④ 解码侧需要把 token id 对应的字节串拼接后再按 UTF-8 解码（遇到不完整字节序列需容错）；⑤ 生产实现还要加预分词正则，决定哪些片段内部允许 merge（避免跨词/跨标点产生奇怪合并）。解决的问题：基础字母表从「随语料增长的 Unicode 字符集」变成封闭的 256，彻底消除 `<unk>`，统一处理中文（3 字节/字）、emoji（4 字节）等所有语言与符号，embedding 表规模可控。代价：同一段非 ASCII 文本的字节级基础序列更长，需要更多 merge 才能压缩到接近字符级的 token 数；词表要容纳大量多字节合并 token；预分词规则与特殊 token 处理增加了工程复杂度。

</details>
