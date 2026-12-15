# T0-02 · 手写最小堆实现流式 Top-K Token 筛选 · 教学讲义

> 难度：Medium ｜ 限时：20 min ｜ 考点：手写二叉堆、流式剪枝、确定性 tie-break ｜ 工程场景：LLM 采样器在 15 万词表 logits 上取 Top-K

## 0. 学习目标

- 能不看参考实现手写一个完整的二叉最小堆（`sift_up` / `sift_down` / `push` / `replace_root` / `pop`），并说明每个函数的循环不变量。
- 能证明「堆顶 = 当前 Top-K 中最差候选」这一流式剪枝为何正确，并独立推出时间 $O(V\log K)$、空间 $O(K)$ 的复杂度账本。
- 能实现带二级排序键的确定性 Top-K：分数降序，分数并列时 `token_id` 升序，并能手工推演 `(score, token_id)` 二元组的堆演化。
- 能识别两种典型静默 Bug——下沉漏比较右子节点、并列分数缺 tie-breaker——并说清它们为什么在常规输入下完全不暴露。

## 1. 题目在考什么

**考点定位。** 这道题表面考「Top-K」，实际考三件更底层的事：**第一，二叉堆的索引与不变量**。`parent = (i-1)//2`、`left = 2i+1`、`right = 2i+2`，`sift_down` 必须在两个子节点里选「更差」的那个，否则堆序被破坏；**第二，流式算法的剪枝逻辑**。为什么维护大小为 $K$ 的最小堆，而不是最大堆或全量堆？因为流式筛选要随时回答「当前 Top-K 里最差的是谁」，拿它当准入门槛，新元素只有越过门槛才配进入，否则 $O(1)$ 丢弃；**第三，排序键的完整性**。Top-K 的边界由「第 $K$ 名与第 $K+1$ 名谁更好」决定，若分数相同而没有二级键，输出就依赖到达顺序与堆内部布局，不可复现。面试官爱问这道题，是因为它同时覆盖数据结构、算法正确性证明与工程确定性，且很容易在细节处翻车。

**与真实系统的对应。** 真实 LLM 推理中，最后一步是 `vocab_size × 1` 的 logits 向量（Qwen2.5 量级 $V = 152{,}064$），采样器要做 temperature、top-k、top-p 等过滤。vLLM 的采样器在 `vllm/model_executor/layers/sampler.py` 中对 logits 施加各类 warper，top-k / top-p 最终由排序或选择 kernel 完成；FlashInfer 等库提供 GPU 原生的 top-k 算子。**要诚实说明边界**：本题是 CPU 侧「手写最小堆」的训练，真实 GPU 上的 top-k 并不会用 Python 堆——SIMT 线程不适合做串行堆维护，GPU 上通常用 sort-based 或 radix-select 一类并行选择的 kernel。但两者共享同一个算法思想：只维护 $O(K)$ 的候选集、用门槛剪掉大部分元素；本题的最小堆正是这个思想最直观、可手算的 CPU 版本。

**在 24 题体系中的位置。** 本题是 T0 第 2 题，属于「在线窗口 / 优先队列」母题。前置：数组索引与循环不变式（无专门前置题）；后续直接衔接 **T2-05（Temperature + Top-K + Top-P 联合采样器）**：本题只做「取前 K 个」，T2-05 要在此基础上做温度缩放与核采样（nucleus），并处理过滤后概率归一化；**T3-04（投机采样）** 里接受/拒绝与残差重采样也依赖候选分布的顺序统计。关联 **T0-01（LRU）**：两者都是大小为 $K$ 的在线结构，T0-01 用链表按「访问时间」维护顺序，本题用堆按「分数 + token_id」维护顺序；**T1-03（GQA）** 产出的注意力结果最终会影响 logits 的数值分布，从而决定并列有多常见。

## 2. 数学推导

**定义。** 给定候选集合 $C = \{(s_i, t_i)\}_{i=0}^{V-1}$，其中 $s_i$ 是分数、$t_i$ 是 token id。定义严格全序（"更好"）：

$$
(a_s, a_t) \succ (b_s, b_t) \iff a_s > b_s \;\text{或}\; \bigl(a_s = b_s \;\text{且}\; a_t < b_t\bigr).
$$

也就是说排序键是 $(s, -t)$ 按字典序降序。题目要求返回按 $\succ$ 排序的前 $K = \min(k, V)$ 个元素；若用 $k' = \min(k, V)$ 表示实际截断后的堆大小，则输出长度恒为 $k'$。定义「更差」$a \prec b \iff b \succ a$，即

$$
\text{worse}(a, b) \iff a_s < b_s \;\text{或}\; \bigl(a_s = b_s \;\text{且}\; a_t > b_t\bigr).
$$

**最小堆不变量。** 把堆存成数组 $h[0..m-1]$，对任意 $i$ 满足：若 $2i+1 < m$，则 $\text{worse}(h[i], h[2i+1])$ 为假（父节点不差于左子）；若 $2i+2 < m$，同理对右子成立。等价地，每个父节点都「不差于」它的孩子，于是堆顶 $h[0]$ 是整个堆里**最差**的元素。注意这里「最小堆」的「小」是按 $\text{worse}$ 这个偏序定义的，不是数值最小，而是「按排序键最靠后」。

**流式算法与正确性证明。**

```text
heap = []
for item in C:                              # 按输入顺序逐个处理，O(V)
    if len(heap) < k': push(heap, item)     # 前 k' 个先填满，O(log K)
    elif worse(heap[0], item):              # item 比当前门槛更好
        replace_root(heap, item)            # 替换堆顶并下沉，O(log K)
    # else: 直接丢弃，O(1)
ans = reverse([pop(heap) for _ in range(k')])
```

**循环不变量**：处理完前 $t$ 个元素后，① 堆的大小为 $\min(t, k')$；② 堆中元素恰为前 $t$ 个元素里按 $\succ$ 最好的 $\min(t, k')$ 个；③ 堆顶是堆中最差的元素。

- 基础：$t=0$ 时空堆满足。
- 归纳：设处理完 $t$ 个元素满足不变量，考虑第 $t+1$ 个 $x$。若堆未满，直接入堆，堆中即前 $t+1$ 个里全部元素（数量小于 $k'$），满足。若堆已满且 $x$ 不优于堆顶 $r$，则 $r \prec x$，堆里其余 $k'-1$ 个元素都不差于 $r$、因此也都不差于 $x$；这 $k'$ 个元素都优于或等于 $x$，所以 $x$ 不可能进入前 $k'$，丢弃正确。若 $x$ 优于 $r$，则 $x$ 必在前 $k'$ 中，而原堆中除 $r$ 外的 $k'-1$ 个仍在前 $k'$，把 $r$ 换成 $x$ 即得新的前 $k'$ 集合。$\square$

**输出顺序**：弹出堆顶得到的序列是「从最差到最好」的非降序（按 $\succ$ 为逆序）；反转后得到按 $\succ$ 严格降序（即分数降序、并列时 token_id 升序）的结果。特别地，由于严格全序中不存在两个「相等」的元素（`token_id` 唯一时），反转后的序列是确定的——这就是 tie-break 的作用。

**复杂度账本。** 前 $k'$ 个元素逐个 `push` 最多 $k'$ 次上浮，每次 $O(\log k')$，合计 $O(k'\log k')$；之后 $V-k'$ 个元素各做 1 次堆顶比较（$O(1)$），只有优于门槛才执行一次 `replace_root`（$O(\log k')$），最坏 $V$ 次。因此最坏时间

$$
T_{\text{heap}}(V, K) = O\bigl(K\log K + (V-K) + V\log K\bigr) = O(V\log K),
$$

空间 $O(K)$。对照全排序：$O(V\log V)$ 时间 + $O(V)$ 空间。

**手算例子：右子节点陷阱（`degenerate_right_child_trap`）。** 输入 `scores=[1.0, 3.0, 2.0, 2.5, 2.75]`、`token_ids=[0,1,2,3,4]`、$k=3$。按到达顺序逐个处理，堆数组（括号内为 `(score, token_id)`）演化如下：

| 步骤 | 到达元素 | 动作 | 正确堆（数组，0 为堆顶） | 堆顶含义 |
|---|---|---|---|---|
| 1 | `(1.0, 0)` | `push` | `[(1.0,0)]` | 最差 (1.0,0) |
| 2 | `(3.0, 1)` | `push`，与父 (1.0,0) 比较：不更差，停 | `[(1.0,0), (3.0,1)]` | 最差 (1.0,0) |
| 3 | `(2.0, 2)` | `push`，与父 (1.0,0) 比较：不更差，停 | `[(1.0,0), (3.0,1), (2.0,2)]` | 最差 (1.0,0)，堆满 |
| 4 | `(2.5, 3)` | 优于堆顶 (1.0,0) → `replace_root`：根换 (2.5,3)，下沉时**比较左右子**，右子 (2.0,2) 更差 → 与右子换 | `[(2.0,2), (3.0,1), (2.5,3)]` | 最差 (2.0,2) |
| 5 | `(2.75, 4)` | 优于堆顶 (2.0,2) → `replace_root`：根换 (2.75,4)，下沉时右子 (2.5,3) 更差 → 与右子换 | `[(2.5,3), (3.0,1), (2.75,4)]` | 最差 (2.5,3) |
| 6 | 结束 | 依次弹出并反转 | 弹出序 `[(2.5,3), (2.75,4), (3.0,1)]`，反转 → `[(3.0,1), (2.75,4), (2.5,3)]` | Top-3 正确 |

关键在第 4 步：如果像 `buggy_1` 那样只和左子 `(3.0,1)` 比较，会发现 `(3.0,1)` 不更差，于是一次都不换，堆顶停留在 `(2.5,3)`——而真正的最差元素 `(2.0,2)` 藏在右子位置。于是第 5 步用错误门槛 `(2.5,3)` 判断：`(2.75,4)` 优于它，替换后仍不比较右子，堆变成 `[(2.75,4), (3.0,1), (2.0,2)]`；最终弹出反转得到 `[(3.0,1), (2.0,2), (2.75,4)]`，集合里混进了 2.0、挤掉了 2.5。这就是「堆顶不再是最差候选 → 误杀真正该保留的元素」的完整机制。

**为什么 tie-break 在 fp16 下不是小概率事件（复核 meta 数字）。** 先看 fp16 的表示精度：尾数 10 bit，相对精度 $2^{-11} \approx 4.88\times 10^{-4}$；在 $|x| \in [4, 8)$ 区间，指数为 $2$，相邻可表示值的间距（ulp）是 $2^2 \cdot 2^{-10} = 2^{-8} \approx 3.91\times 10^{-3}$。meta 的 `defense_qa` 用 $5 \times 4.88\times 10^{-4} \approx 2.44\times 10^{-3}$ 估 ulp，用的是相对精度的下界，比真实间距小 1.6 倍；更关键的是 meta 随后估出「约 62 个相邻并列点」，这个数字偏小三个数量级。正确估法是直接数「可表示值桶」：$[-12, 12]$ 内 fp16 的正负有限可表示值约 1.9 万个，而 $V = 152{,}000$ 个近似 $N(0, 3^2)$ 的 logit 只落到约 1.62 万个不同值上；排序后相邻的 151,999 对里，约 135,780 对是**精确并列**，99.65% 的相邻间距甚至小于一个 ulp（中位间距约 $5.2\times 10^{-5}$）。结论：在 fp16 / 量化后的 logits 上，并列是常态而不是边界情况，二级 tie-break 是采样器正确性的一部分。（meta 的结论「必须 tie-break」成立，只是 `62` 这个数偏小；本讲义给出复核后的口径。）

## 3. 维度推演

本题是纯 Python 算法题，没有张量维度和连续性问题；它的「维度」是接口契约、堆数组的索引几何与输入规模边界，必须与 `meta.yaml` 的 `io_contract` 对齐：

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `scores` | `list[float]`，长度 $V$（可为 0） | 允许大量相同分数；纯 Python 浮点 |
| `token_ids` | `list[int]`，长度 $V$ | 与 `scores` 逐位对应；长度不等抛 `ValueError`；不要求有序 |
| `k` | 标量 `int` | $k \le 0$ 返回 `[]`；$k > V$ 时等价于 $k = V$ |
| 返回 | `list[tuple[float, int]]`，长度 $\min(k, V)$ | `score` 严格降序；并列时 `token_id` 严格升序 |

**堆数组的索引几何（中间结构形状）**：

| 量 | 公式 | $K=50$ 时 | $K=3$ 时 |
|---|---|---|---|
| 堆容量 / 最大长度 | $\min(k, V)$ | 50 | 3 |
| 根节点 | `h[0]` | 最差候选 | 最差候选 |
| 节点 $i$ 的父 | `(i - 1) // 2` | 0..24 | 0..1 |
| 节点 $i$ 的左子 | `2*i + 1` | 1..49 的有效范围 | 1..2 |
| 节点 $i$ 的右子 | `2*i + 2` | 2..50 | 2 |
| 树高 / 单次下沉最多比较次数 | $\lceil \log_2(K+1) \rceil$ | 6 | 2 |
| 完整二叉树节点区间 | 第 $d$ 层 $[2^d-1, 2^{d+1}-2]$ | 第 5 层收尾 | 第 1 层收尾 |

**常规规模走查**：`normal_aligned`（$V=16, k=4$，分数互异）的最终结果是 `[(2.0, 3), (1.5, 2), (1.0, 1), (0.5, 0)]`——前四名恰好是流的前四个 token（`scores=[0.5, 1.0, 1.5, 2.0, ...]`），堆在填满后每次都发生替换，能顺带检验 `replace_root` 的下沉路径。`prime_shape`（$V=37, k=3$）返回 `[(3.0, 2), (2.0, 1), (1.0, 0)]`，质数规模只是防止「按 2 的幂对齐」的偶然性。**退化规模**：`degenerate_k_gt_vocab`（$V=3, k=5$）把 $k$ 钳到 3，返回 `[(3.0,1), (2.0,2), (1.0,0)]`；`degenerate_k_one`（$k=1$）只保留全局最大，返回 `[(2.4, 1)]`——此时堆始终只有一个元素，`sift_down` 完全不会被调用，所以 `buggy_1` 在 $k=1$ 上也「看起来正确」。

**乱序 / 交错输入（`noncontiguous_interleaved`，$k=2$）**：`token_ids` 是 `[7, 2, 10, 4, 0, 9, 5, 1, 8]` 这种非单调序列，`scores=[0.7, -0.3, 1.9, 0.1, -1.2, 2.4, 0.5, -0.8, 1.1]`。正确结果是 `[(2.4, 9), (1.9, 10)]`。因为算法只按到达顺序处理、用 `(score, -token_id)` 比较，`token_ids` 是否递增与结果无关。**关于「非连续」**：本题的 `noncontiguous` 指「乱序 / 交错 token 输入流」，不是张量非连续；没有 `.contiguous()` 或 stride 问题。真正要防的是「实现偷偷用 `token_ids` 的下标当排名」或「假设输入已按 token_id 排序」。

**边界值清单（与测试用例一一对应）**：`V=0` → 返回 `[]`；`k<=0`（含 `-5`）→ 返回 `[]`；`len(scores) != len(token_ids)` → `ValueError`；`k > V` → 截断到 $V$；全并列 → 按 token_id 升序取前 $K$。reference 的 docstring 明确排除了 NaN 分数：若传入 NaN，`_is_worse` 的两个分支都按 `!=` 与 `<` 比较，结果会退化为未定义行为；真实采样器在 softmax 前应保证 logits 有限。

## 4. 参考实现逐段精讲

reference 共 129 行，可以分成「比较器 → 三个堆原语 → 主流程」三层。

**① 比较器 `_is_worse`（`reference.py:23-31`）。** 这是整个实现的语义核心：

```python
def _is_worse(left, right):
    if left[0] != right[0]:
        return left[0] < right[0]
    return left[1] > right[1]
```

分数不同时，低分更差；分数相同时，**token_id 大者更差**——这样堆顶永远是该保留集合里「分数最低、并列时 id 最大」的候选，被挤出的是 id 较大的那个，最终保留下来的并列项就是 id 较小的那些，反转后自然得到 token_id 升序。如果这里写成 `left[1] < right[1]`，并列时就会保留大 id、输出降序（自测题 Q2）。注意项目里所有比较都只经由这一个函数，堆本身不关心 `(score, token_id)` 的具体含义，这让 tie-break 规则只有一个改动点。

**② `_sift_up`（`reference.py:34-44`）。** 新元素放在堆尾，沿父链上浮；实现采用「空洞法」：

```python
item = heap[index]
while index > 0:
    parent = (index - 1) // 2
    if _is_worse(item, heap[parent]):
        heap[index] = heap[parent]
        index = parent
    else:
        break
heap[index] = item
```

如果 `item` 比父节点更差，就把父节点下移到空位，继续往上看；否则停止，最后把 `item` 写进空位。相比「发现逆序就 `heap[i], heap[p] = heap[p], heap[i]` 交换」，空洞法少一半写操作。终止条件 `index > 0` 保证根节点不会越界。

**③ `_sift_down`（`reference.py:47-67`）。** 这是最容易写错的地方，也是 `buggy_1` 的病灶：

```python
left = 2 * index + 1
if left >= size:
    break
right = left + 1
child = left
if right < size and _is_worse(heap[right], heap[left]):
    child = right
if not _is_worse(heap[child], item):
    break
heap[index] = heap[child]
index = child
```

先取左子；若右子存在且比左子更差，就把 `child` 切到右子；再拿 `child` 与待下沉的 `item` 比较，只有 `child` 更差才继续下沉。**为什么必须选「更差」的子节点？** 因为最小堆要求父节点不差于两个孩子：若你只把 `item` 与左子比较，换下去后 `item` 可能仍比右子更差，堆序就破了。代码注释（`reference.py:50-51`）也专门提醒了这一点。`right < size` 这个条件保证只有左子、没有右子的节点（完全二叉树的最后一个内部节点）不会越界。

**④ 三个封装：`_heap_push` / `_heap_replace_root` / `_heap_pop`（`reference.py:70-89`）。**

```python
def _heap_push(heap, item):
    heap.append(item)
    _sift_up(heap, len(heap) - 1)

def _heap_replace_root(heap, item):
    heap[0] = item
    _sift_down(heap, 0)

def _heap_pop(heap):
    last = heap.pop()
    if not heap:
        return last
    root = heap[0]
    heap[0] = last
    _sift_down(heap, 0)
    return root
```

`_heap_replace_root` 比「先 `pop` 再 `push`」少一次 $O(\log K)$ 操作，是流式替换的关键优化：堆顶直接换新值再下沉，因为新值优于旧堆顶，它只可能向下沉、不可能上浮（若新值比旧堆顶更差根本不会进这个分支）。`_heap_pop` 先把末尾元素弹出、记下旧根；若堆已空直接返回末尾元素；否则把末尾元素放到根位、下沉修复，返回旧根。注意 `last = heap.pop()` 在堆大小为 1 时返回的就是唯一元素，必须走 `if not heap: return last` 分支。

**⑤ 主流程 `streaming_topk`（`reference.py:92-129`）。**

- 入口先把 `scores` / `token_ids` 逐项转成 `float` / `int`（`reference.py:103-104`），再校验长度一致（`reference.py:105-108`）；这样返回的一定是原生 `(float, int)` 二元组，而不是 numpy 标量或 `bool`。
- `k = int(k)`；`if k <= 0 or not score_list: return []`；`if k > len(score_list): k = len(score_list)`（`reference.py:110-114`）。先处理 $k \le 0$ 与空输入，再钳 $k$，顺序保证 $k$ 永远落在 $1..V$。
- 流式主循环（`reference.py:116-123`）：前 $k$ 个直接 `_heap_push`；之后只有 `_is_worse(heap[0], item)` 为真才 `_heap_replace_root`，否则不碰堆。
- 收尾（`reference.py:125-129`）：`while heap: ordered.append(_heap_pop(heap))`，然后 `ordered.reverse()`。**不要**在流式过程中尝试维护有序输出，那样会把复杂度推回 $O(VK)$。

**不变量 / 检查点：**

1. **堆序**：对所有 $i$，若子节点存在，则 `not _is_worse(heap[i], heap[child])`；特别地 `heap[0]` 是最差元素。写完可在随机输入上断言「`heap[0] == min(heap, key=...)`」。
2. **集合正确性**：流式结束后，堆中元素集合等于「全量按 `(score, -token_id)` 排序后的前 $k$ 个」，可用测试里的 $O(VK)$ 暴力选择交叉验证（`test_streaming_matches_bruteforce_on_random_inputs`）。
3. **输出序**：对任意相邻两项 `result[i]`、`result[i+1]`，`result[i]` 必须优于 `result[i+1]`；等价于 `score` 非增、并列时 `token_id` 严格递增。
4. **长度**：`len(result) == min(max(k, 0), V)`；空输入或 $k\le0$ 时为空列表。
5. **类型**：每个元素都是 Python 原生 `tuple[float, int]`（`float(score)`、`int(token)` 已显式转换）。

## 5. 静默 Bug 复盘

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | `_sift_down` 只比较左子 `left`，漏掉 `right = left+1` 可能更差的情况；堆序被破坏，堆顶不再是最差候选 | 堆内出现「右子比左子更差」的布局，且随后还要用堆顶做替换判断；$K\ge3$ 时才会发生 | `degenerate_right_child_trap`（$k=3$，`scores=[1.0,3.0,2.0,2.5,2.75]`） | `NUMERICAL_FAIL`：期望 `[(3.0,1),(2.75,4),(2.5,3)]`，实际 `[(3.0,1),(2.0,2),(2.75,4)]` | 在 `_sift_down` 里补 2 行：`if right < size and _is_worse(heap[right], heap[left]): child = right` |
| `buggy_2.py` | `_is_worse` 只写 `left[0] < right[0]`，分数并列时没有二级比较；并列项的去留依赖到达顺序，弹出顺序由堆布局决定 | 输入中存在相同 score（尤其是 Top-K 边界上并列），且并列项的 token_id 顺序与到达顺序不一致 | `degenerate_ties`（`scores=[0.5]*5`，`token_ids=[5,3,9,1,7]`，$k=3$） | `NUMERICAL_FAIL`：期望 `[(0.5,1),(0.5,3),(0.5,5)]`，实际 `[(0.5,3),(0.5,9),(0.5,5)]` | 在 `_is_worse` 里补并列分支：`return left[1] > right[1]` |

**为什么它们是「静默」的。**

- `buggy_1`：$k=1$ 时堆长 1，`sift_down` 从不执行；$k=2$ 时堆内只有一个子节点（左边），也只比较左子；当 heap 恰好退化成「右子不更差」的形态时，单边比较的结果与双边比较一致。本套 `CASE_SPECS` 中 `normal_aligned`（$k=4$，但数据恰好没踩中）、`prime_shape`、`degenerate_k_gt_vocab`、`degenerate_k_one`、`noncontiguous_interleaved`（$k=2$）全部通过，第一个失败点是专门构造的 `degenerate_right_child_trap`。代码不报错、不告警，返回的每个元素也都是合法 `(float, int)` 对；只有把「哪几个 token 进了 Top-K」和「输出顺序」逐项比对才能发现。
- `buggy_2`：分数两两互异时，`left[0] < right[0]` 与完整比较完全等价，`normal_aligned` / `prime_shape` / `degenerate_k_gt_vocab` / `degenerate_k_one` / `degenerate_right_child_trap` / `noncontiguous_interleaved` 都通过；只有全并列的 `degenerate_ties` 暴露。真实场景中 fp16 / 量化 logits 的并列非常常见（见第 2 节复核：152k 个 logit 只有约 1.6 万个不同 fp16 值），所以这不是「测试凑出来的边缘」，而是会在线上造成「同一输入两次采样结果不同」的确定性事故。

**修复的 diff 级说明。**

- `buggy_1`：

```python
child = left
if right < size and _is_worse(heap[right], heap[left]):
    child = right
if not _is_worse(heap[child], item):
```

- `buggy_2`：

```python
def _is_worse(left, right):
    if left[0] != right[0]:
        return left[0] < right[0]
    return left[1] > right[1]
```

**测试套件如何抓住它们。** `CASE_SPECS` 的 `degenerate_right_child_trap` 与 `degenerate_ties` 是针对这两个 bug 的定向用例；此外 pytest 里还有不依赖参考实现的独立测试：`test_streaming_matches_bruteforce_on_random_inputs`（用 $O(VK)$ 暴力选择做交叉验证）、`test_ties_break_by_ascending_token_id`、`test_output_is_ordered_by_score_then_token_id`、`test_k_one_returns_argmax`、`test_k_greater_than_vocab_returns_everything_sorted`、`test_degenerate_k_and_empty_inputs`、`test_length_mismatch_raises`。注意 `test_ties_break_by_ascending_token_id` 里的第二个断言：`streaming_topk([0.5,0.5,0.5], [9,1,5], 1) == [(0.5, 1)]`——$k=1$ 且并列时必须选 id 最小的那个，这能把「并列时直接丢弃后来者」的错误也一起抓住。

## 6. 面试防伪追问

### 追问 1（meta）：$V=152000$ 取 Top-50，维护大小为 $K$ 的最小堆的时间复杂度是多少？相比全排序快多少？

**回答。** 流式最小堆：前 $K$ 个元素入堆（参考实现逐个 `push`，即 $O(K\log K)$；若用 `heapify` 可做到 $O(K)$，但这不影响渐近主项）；随后 $V-K$ 个元素每个只与堆顶做 1 次比较（$O(1)$），只有优于堆顶才执行一次 `replace_root` 下沉 $O(\log K)$。因此最坏时间 $O(V\log K)$、空间 $O(K)$；最优/平均情况下大多数元素被 $O(1)$ 丢弃，实际比较次数接近 $V$。全排序是 $O(V\log V)$ 时间 + $O(V)$ 空间，再取前 50。由于 $\log_2 50 \approx 5.64$、$\log_2 152000 \approx 17.21$，流式堆的比较量约为全排序的 $5.64/17.21 \approx 33\%$（若每次替换都下沉到叶，系数更高）。

**数字核算（复核 meta，修正一处笔误）。** 取上界 $\lceil \log_2 50 \rceil = 6$：

- 流式堆最坏比较次数 $= (V-K) + V \times 6 = 151{,}950 + 912{,}000 = 1{,}063{,}950 \approx 1.06\times 10^6$。
- 全排序（归并 / 快排 / 堆排）比较量级 $= V \cdot \log_2 V = 152{,}000 \times 17.214 \approx 2.62\times 10^6$。
- 比值 $= 2.62\times 10^6 / 1.06\times 10^6 \approx 2.46$，即流式堆的比较量约为全排序的 **40.7%**，省掉约 **59%** 的比较。若按实际 $\log_2 50 = 5.64$ 计，替换下沉部分为 $152{,}000 \times 5.64 \approx 8.57\times 10^5$，总比较约 $1.01\times 10^6$，比值约 2.58 倍（约 39%）。**meta 的 `calculation` 里写的 2.5 倍是对的，但 `answer` 里说「约 1/3」不一致；复核后的正确口径是「约 40%，即 2.5 倍左右」**，不是 1/3。另外 meta 说「先 $O(K)$ 建堆」，参考实现实际上是逐个 `push`（$O(K\log K)$），属于渐近可忽略的常数差异，但口径应以代码为准。

**内存。** 堆里只有 50 个 `(float, int)` 二元组：CPython 中一个二元组 56 B + float 24 B + 较大 int 28 B + 列表指针 8 B，合计约 116 B/项，50 项约 5.8 KB（meta 的「~4 KB」量级一致）。若把全量候选物化成 Python 二元组列表，约 $152{,}000 \times 116\,B \approx 17.7\,MB$；即使按紧凑的 32 B/元素估也约 4.9 MB。因此「堆只占几 KB、全排序缓冲是几 MB 到十几 MB」的结论成立，量级差约 1000 倍。

### 追问 2（meta）：为什么流式 Top-K 维护的是最小堆，而不是最大堆？$K$ 和 $V$ 谁决定堆的大小？

**回答。** 因为流式筛选需要随时回答「当前 Top-K 里最差的那个是谁」，用它当准入门槛：新元素只有比门槛更好才需要进入（$O(\log K)$ 替换），否则 $O(1)$ 丢弃。最小堆的堆顶恰好是这 $K$ 个元素中的最小者（按 `worse` 定义最差），正好承担门槛角色。若用大小为 $K$ 的最大堆，堆顶是当前第 1 名，拿它做淘汰判据是错的；若用大小为 $V$ 的最大堆先建全量堆，则内存回到 $O(V)$、建堆 $O(V)$、再弹 $K$ 次 $O(K\log V)$，丧失流式的空间优势。堆的大小由截断后的 $K = \min(k, V)$ 决定，与 $V$ 无关；最后弹出 $K$ 次再反转，得到分数降序、并列 token_id 升序的结果。

**数字核算。** $V=152{,}000, K=50$：

- 方案 A（大小 $K$ 的最小堆）：内存 $O(50)$；最坏比较 $1.06\times 10^6$；收尾弹出 $50$ 次，每次 $O(\log 50)$，约 $50 \times 5.64 \approx 282$ 次比较。
- 方案 B（大小 $V$ 的最大堆）：建堆 $O(V)$ 约 $1.5\times 10^5$ 次比较（实际建堆比较次数约 $2V$）；再弹 50 次 $O(K\log V)$，每次约 $\log_2 V \approx 17.2$，合计约 $50 \times 17.2 \approx 860$ 次；比较总量约 $1.53\times 10^5$，看起来比方案 A 少，但内存是 $O(V)$（Python 对象约十几 MB 到 4.9 MB 紧凑缓冲），且必须先把全量 logits 搬进堆。在流式 / 显存受限场景，logits 本就在显存里，多一份 $O(V)$ 缓冲就要多一次 HBM 往返，不可接受。
- 补充：还可以用「Quickselect / radix select 找第 $K$ 大，再对 $K$ 个元素排序」，期望 $O(V) + O(K\log K)$，在 GPU 上更常见；但它需要随机访存、不是单 pass 流式，且最坏情况需要额外保证。流式堆的价值在于**单 pass、最坏 $O(V\log K)$、$O(K)$ 空间、确定性**。

### 追问 3（meta）：分数并列时为什么必须做 `token_id` 二级 tie-break？fp16 logits 下这种并列有多常见？

**回答。** Top-K 的边界（第 $K$ 名与第 $K+1$ 名同分）决定哪个 token 被保留；若 tie-break 不确定，同一请求在相同 logits 下可能采样到不同候选，导致评测不可复现、分布式各样卡结果不一致。工程上统一约定：score 降序，score 相等时 token_id 升序（小 id 优先），这样输出是输入集合的确定性函数，且与到达顺序、堆内部布局无关。fp16 只有 10 bit 尾数，量化后大量 logits 会落在同一可表示值上，并列并不罕见——事实上比 meta 估的「62 个相邻并列点」常见得多。

**数字核算（复核并修正 meta）。** 设 logits 近似 $N(0, 3^2)$、$V=152{,}000$，转 fp16 后排序：

- $|x| \in [4, 8)$ 的 fp16 间距是 $2^{-8} \approx 3.91\times 10^{-3}$；meta 用 $5 \times 2^{-11} \approx 2.44\times 10^{-3}$，把间距低估了约 1.6 倍。
- 可表示值桶：$[-12, 12]$ 内正负有限 fp16 值约 1.9 万个；152k 个高斯样本实际只映到约 1.62 万个不同 fp16 值，平均每个被占用的桶约 9.4 个 token。
- 排序后相邻 151,999 对中，约 **135,780 对是精确相等**，99.65% 的相邻间距小于一个 ulp（中位间距约 $5.2\times 10^{-5}$）。
- 因此并列不是「62 个点」的边缘事件，而是 Top-K 边界上的常态：Top-50 的第 50/51 名落在同一 fp16 网格点上的概率很高，tie-break 直接决定采样候选集合。

### 进阶追问（meta 之外）：如果还要做 top-p（nucleus）过滤，流式最小堆还能直接用吗？

**回答。** 不能直接用，需要区分两种目标。Top-K 只要求「前 $K$ 大」，流式最小堆给出的是无序集合 + 收尾排序，完全够用。Top-p 则要求「按概率降序累加，直到累计概率首次超过 $p$，保留这批 token 并重新归一化」——它依赖**完整的降序前缀和**，阈值由分布本身决定，无法在只看到堆顶（当前最差）时提前剪枝：一个当前看起来很小的候选，如果在最终集合里排在前面，它的概率质量仍然影响阈值。工程上通常这样做：

1. **先 top-k 再 top-p**：当 $k$ 不大（如 50）时，先把候选缩到 $K$ 个，再对这 $K$ 个排序、softmax、累加概率并截断，代价 $O(K\log K)$ 很小；这也是 vLLM 等采样器把 top-k 与 top-p 联合过滤的常见组合方式（先按 top-k 掩码，再在剩余候选上按 top-p 阈值过滤）。
2. **只用 top-p、不设 k**：需要对 $V$ 个 logits 排序或做多轮阈值选择（two-pass：先求阈值再过滤），复杂度回到 $O(V\log V)$ 或 $O(V)$ 期望；这时流式堆只能用于「先粗筛出足够大的候选集合」，不能保证不丢东西。
3. **数值细节**：top-p 的累计概率必须在**温度缩放后**的 softmax 上计算，且过滤后要重新归一化；并列分数的顺序同样要用 tie-break 固定，否则阈值边界上的去留不可复现。

**数字核算。** $V=152{,}000$、$k=50$、$p=0.9$：先取 top-50 的流式堆最坏约 $1.06\times 10^6$ 次比较，收尾排序 $50\log_2 50 \approx 282$ 次；top-p 在 50 个候选上做 softmax 与累加只需几十次运算，总成本与全量排序的 $2.62\times 10^6$ 相比仍省一半以上。若把 $k$ 设成 1000 甚至不设 k，则流式堆的 $O(V\log K)$ 优势仍在，但收尾要排序 $K$ 个、top-p 累计也要 $O(K)$，需要按 $K$ 与 $p$ 的实际取值权衡。这也是 T2-05 会展开的核心取舍。

## 7. 常见误区与边界清单

1. **用最大堆而不是最小堆**：堆顶变成第 1 名，拿它当门槛会把后面的好候选全部拒之门外。错误现象：结果只剩第一个元素或明显偏差；记住「门槛 = 当前 Top-K 里最差者 → 最小堆」。
2. **`sift_down` 只比较左子**：右子更差时堆顶不是全局最差，流式淘汰会误杀高分候选（`buggy_1`）。正确写法是先在两子中选出「更差」者再与当前节点比较；只有左子时 `right < size` 短路。
3. **并列分数不做二级比较**：`_is_worse` 只比 `score`，并列项的去留和输出顺序由到达顺序与堆布局决定（`buggy_2`）。正确写法：`left[0] != right[0]` 时比分数，否则 `left[1] > right[1]`。
4. **tie-break 方向写反**：把「更差」定义成 `left[1] < right[1]`，并列时反而保留大 id、输出降序；自测题 Q2 会专门考这个方向。
5. **k 大于词表长度（`k > V`）未钳制**：直接拿 $k$ 当堆容量会在收尾 `pop` 时越界或死循环；正确做法是先把 $k$ 钳到 $V$，或保证入堆与弹出都以实际堆大小为准。`degenerate_k_gt_vocab`（$V=3,k=5$）专门覆盖。
6. **退化 k 与空输入**：`k=1` 时堆长 1、`sift_down` 永不执行，`replace_root` 只是把根换成更好的候选，`_heap_pop` 的 `if not heap: return last` 必须保留，否则会访问空堆（并列且 $k=1$ 时还要选 id 最小者，见 `degenerate_k_one` 与 `test_k_one_returns_argmax`）；`k<=0`、`k=-5`、`scores=[]` 都必须安全返回 `[]`，不能因 `range(k)` 为负或 `k > V` 分支报错（`test_degenerate_k_and_empty_inputs`）。
7. **`scores` 与 `token_ids` 长度不一致**：必须显式抛 `ValueError`，不能靠 `zip` 静默截断到较短者；`test_length_mismatch_raises` 覆盖。
8. **乱序 `token_ids` 输入**：算法不能假设 `token_ids` 递增或等于下标；`noncontiguous_interleaved` 的 token 到达顺序与 id 大小无关，结果只由 `(score, -token_id)` 决定。注意 `normal_aligned` 里 `token_ids=list(range(16))`、前 4 名恰是前 4 个 token 的构造只是方便手算，不是算法前提。
9. **输出类型**：必须返回 Python 原生 `(float, int)` 二元组；若把输入里的 `bool`、`numpy.float32` 直接塞进结果，结构比较会失败。reference 在入口统一 `float()` / `int()`。
10. **NaN / 重复 token_id 与禁用库**：reference 的 docstring 明确只保证「NaN 以外」的分数；NaN 会让 `_is_worse` 的两个比较都为假，行为未定义，应在调用前清理。若 `token_ids` 有重复，reference 不会去重（`zip` 保留全部），Top-K 中可能出现同一个 id 两次——真实词表下标应唯一，但契约没有禁止重复。另外 `heapq` / `sorted` / `torch.topk` 被 `meta.banned_calls` 禁用，Gate 1 的 AST 检查会拦截；用 `sorted` 还会退化成 $O(V\log V)$，失去本题的复杂度考点。

## 8. 延伸与关联

- **关联题目**：**T2-05（Temperature + Top-K + Top-P 联合采样器）**——本题的 Top-K 是采样过滤的第一步，T2-05 要叠加温度缩放、top-p 累计阈值与重归一化；**T3-04（投机采样拒绝采样）**——接受/拒绝与残差重采样依赖候选分布与顺序统计，tie-break 与数值稳定性同样关键；**T0-01（O(1) LRU）**——同为「大小为 $K$ 的在线窗口」，一个淘汰最久未访问、一个淘汰分数最差；**T1-03（Causal GQA）**——注意力输出与 LM head 共同决定 logits 分布，是并列是否常见的上游。
- **论文 / 文档 / 源码**：vLLM 源码 `vllm/model_executor/layers/sampler.py` 与采样参数文档（top-k / top-p 过滤实现）；FlashInfer 的 top-k 算子与论文 *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*；HuggingFace `transformers` 的 `TopKLogitsWarper` / `TopPLogitsWarper` 文档；Python 标准库 `heapq` 文档（作为正确性对照，解题时禁用）；CLRS《算法导论》第 6 章「堆排序」中 `MAX-HEAPIFY` 的双子比较与循环不变式证明。
- **下一题怎么学**：合上讲义，先在纸上把 `degenerate_right_child_trap` 的堆数组演化默写一遍，再手写 `sift_down` 并自测 `k=1/2/3/4`、全并列、$k>V$ 四个边界；然后去做 **T2-05**，把本题的「取前 K 个」扩展成「温度 + Top-K + Top-P + 重归一化」，你会看到 tie-break、数值稳定和过滤顺序如何在一个完整采样器里汇合。

## 9. 自测题

**Q1（数值核算）** 输入 `scores=[0.4, 0.9, 0.9, 0.2, 0.9, 0.7]`、`token_ids=[10, 4, 2, 8, 6, 0]`、$k=3$。写出最终返回的列表，并说明堆里保留的是哪三个 token、为什么。

**Q2（找错题）** 某同学把 `_is_worse` 写成：

```python
def _is_worse(left, right):
    if left[0] != right[0]:
        return left[0] < right[0]
    return left[1] < right[1]   # tie-break
```

用 `scores=[0.5, 0.5, 0.5, 0.5, 0.5]`、`token_ids=[5, 3, 9, 1, 7]`、$k=3$ 运行，输出会是什么？为什么错？应怎么改？

**Q3（数值核算）** 设 $V=152{,}000$、$K=50$。按最坏情况 $\lceil\log_2 50\rceil = 6$ 次下沉估算流式最小堆的比较次数，与全排序 $V\log_2 V$ 比较，求比值与节省比例；若改用「大小 $V$ 的最大堆建堆后弹 50 次」，比较次数是多少？为什么仍然不选它？

**Q4（设计取舍）** 如果最终要的是 top-p 过滤后的候选集合（不设 top-k），流式最小堆能直接完成吗？请给出两种工程上可行的方案，并说明各自代价。

<details>
<summary>参考答案与解析</summary>

**Q1.** 按 `(score, -token_id)` 排序：分数 0.9 的有 token 4、2、6，并列时 token_id 小者优先，故前三为 `(0.9, 2)`、`(0.9, 4)`、`(0.9, 6)`；之后是 `(0.7, 0)`、`(0.4, 10)`、`(0.2, 8)`。最终返回 `[(0.9, 2), (0.9, 4), (0.9, 6)]`。堆里保留的正是 token 4、2、6：前三个入堆后堆为 `[(0.4,10),(0.9,4),(0.9,2)]`；`(0.2,8)` 劣于堆顶 `(0.4,10)` 被丢弃；`(0.9,6)` 优于堆顶，替换后下沉，堆变为 `[(0.9,6),(0.9,4),(0.9,2)]`——6 因为 id 最大而成为堆顶（最差）；随后 `(0.7,0)` 劣于堆顶 0.9，被 $O(1)$ 丢弃。收尾弹出顺序（最差→最好）是 `(0.9,6)`、`(0.9,4)`、`(0.9,2)`，反转得到 `[(0.9,2),(0.9,4),(0.9,6)]`。要点：并列时被淘汰的是 id 较大的候选（若后面再来一个 id 比 6 小的 0.9，它会立刻替换掉堆顶的 6），而不是「先到先得」。

**Q2.** 输出会是 `[(0.5, 9), (0.5, 7), (0.5, 5)]`（分数相同、按 id 降序），而不是契约要求的 `[(0.5, 1), (0.5, 3), (0.5, 5)]`。原因：`_is_worse` 在并列时用 `left[1] < right[1]`，等价于「token_id 小者更差」，于是最小堆的堆顶是最小 id、保留下来的是最大 id 的三个（9、7、5），方向完全反了。正确写法是 `return left[1] > right[1]`，让「token_id 大者更差」，从而保留 id 最小者、输出升序。这类 bug 不会报错、在分数互异时完全不可见，属于典型静默错误。

**Q3.** 流式堆最坏比较次数 $= (152{,}000 - 50) + 152{,}000 \times 6 = 151{,}950 + 912{,}000 = 1{,}063{,}950 \approx 1.06\times 10^6$。全排序 $= 152{,}000 \times \log_2 152{,}000 \approx 152{,}000 \times 17.214 \approx 2.62\times 10^6$。比值 $\approx 2.46$，即流式堆只用约 40.7% 的比较量、省约 59%（若按 $\log_2 50 = 5.64$ 计，总比较约 $1.01\times 10^6$，比值约 2.58）。方案 B：建堆约 $O(V)$（约 15 万量级比较），弹 50 次每次约 $\log_2 V \approx 17.2$，约 860 次，总量约 $1.53\times 10^5$——比较次数看似少于流式堆，但需要先物化全量最大堆，内存 $O(V)$（Python 对象约十几 MB），且要额外一轮 HBM 读写；流式堆只需 $O(K)$（50 个二元组，约 6 KB），还能在数据流式到达时在线完成。因此流式/显存受限场景仍选最小堆方案。

**Q4.** 不能直接用。Top-p 的阈值由「降序概率累计首次超过 $p$」决定，必须知道候选的完整降序（或至少足够精确的前缀），流式堆只维护大小为 $K$ 的集合，且堆顶是「最差」而非「最优」，无法在单 pass 中确定核边界。可行方案：① **两阶段**：先用流式堆取一个足够大的候选集（如 $K=1024$ 或 $K=V$），再对候选排序、温度缩放、softmax、累加概率截断并重归一化；代价 $O(V\log K + K\log K)$（若 $K=V$ 则退化为排序）。② **阈值选择 / 直方图**：对 logits 做一次扫描求近似阈值（例如先算最大值，按固定步长分桶统计质量），再第二遍保留超过阈值的候选并精确累计；GPU 上常用 sort 或 radix-select 配合 prefix-sum 实现。关键点：top-p 必须基于温度缩放后的概率，且并列顺序要固定；实际采样器通常把 top-k 与 top-p 联合应用（先 top-k 缩候选，再 top-p 截断），以兼顾效率与分布质量。

</details>
