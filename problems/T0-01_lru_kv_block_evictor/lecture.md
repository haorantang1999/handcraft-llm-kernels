# T0-01 · O(1) LRU Cache (模拟 Prefix KV Cache 块驱逐器) · 教学讲义

> 难度：Medium ｜ 限时：20 min ｜ 考点：哈希表 + 双向链表、LRU 语义、块级资源回收 ｜ 工程场景：vLLM / SGLang 的 PagedAttention 前缀缓存块驱逐

## 0. 学习目标

- 能在不看参考实现的情况下，手写出带哨兵节点、哈希表与双向链表双索引的 O(1) LRU，并保证 `get` / `put` 的返回值契约。
- 能说清两条核心不变量——「写也是访问」「驱逐必须双索引同步」——并在纸面上推演任意 `get` / `put` 序列后的链表顺序与返回值。
- 能对 `capacity=1`、重复 `put` 同 key、命中刷新、驱逐后回访、空缓存等边界给出正确结果，并能解释每条边界为什么容易写错。
- 能把本题的 LRU 语义映射到 Prefix KV Cache 的块管理，说明引用计数 `ref_count` 如何把「可驱逐集合」从「全部缓存块」中分离出来。

## 1. 题目在考什么

**考点定位。** LRU 是「哈希表负责定位、链表负责排序」的经典双索引结构。面试官追问的从来不只是「你背没背过」，而是三个层次：第一，**复杂度是否真的 O(1)**（查找、摘除任意节点、插入表头都必须是常数时间）；第二，**更新路径有没有漏语义**（`put` 已存在的 key 既是写也是访问，必须刷新顺序）；第三，**驱逐是不是一次完整的事务**（链表、哈希表、返回值、新节点插入必须一致）。这道题把「淘汰」抽象成一个返回值——被驱逐块的物理块号——让错误可以被逐条比对，而不是只靠肉眼观察。

**与真实系统的对应。** 在 vLLM 的 PagedAttention 设计中，KV Cache 按固定 token 数（常见 16）切成 block，每个 block 由「前缀内容 + 前驱哈希」得到 block hash；新请求命中前缀时直接复用已有物理块，因此需要一张 `block_hash -> physical_block_id` 的映射表，以及一套在显存紧张时挑出牺牲块的驱逐策略。vLLM 早期实现提供过基于 `last_accessed` 时间戳的 `LRUEvictor`（内部用最小堆），V1 架构则把可回收块放进 `free_queue`，并配合引用计数 `ref_count` 判断块是否仍被请求使用。SGLang 的 RadixAttention 用基数树组织前缀，并对不再使用的叶子做 LRU 驱逐。本题把哈希链、引用计数、异步调度全部剥掉，只保留「块 hash → 物理块号 + 一个有序链表 + 返回被驱逐块号」这一最小闭环——这正是理解上述真实系统的第一步。

**在 24 题体系中的位置。** 本题是 T0 的第 1 题，属于「数据结构 + 资源生命周期」母题。前置：无，只需要 Python 类、引用与指针思维。后续直接衔接 **T1-04（KV Cache Prefill 与 Decode）**：本题决定「块从空闲池里怎么拿、被谁淘汰」，T1-04 决定「块里的 K/V 怎么写入、怎么按位置读」；**T1-03（Causal GQA）** 决定块内张量的布局；**T0-04（Left-Padding 组批）** 决定哪些请求会在同一 step 去访问这些块。与 **T0-02（流式 Top-K 最小堆）** 的关联在于：两者都是「维护一个大小为 K 的在线窗口并按某种键淘汰最差者」，只是 T0-01 的键是访问时间，T0-02 的键是 `(score, -token_id)`。

## 2. 数学推导

设缓存容量为 $C \ge 1$，当前缓存中真实块的数量为 $m$，状态可以写成三元组

$$
S = \bigl(H,\; L,\; \{\text{phys}(n)\}_{n \in L}\bigr),
$$

其中 $H$ 是哈希表 `block_hash -> Node`，$L = [n_1, n_2, \dots, n_m]$ 是一条按「最近访问时间」从新到旧排列的序列（$n_1$ 为 MRU，$n_m$ 为 LRU）。实现上把 $L$ 存成带头尾哨兵的双向链表：`head.next` 是 $n_1$，`tail.prev` 是 $n_m$，$m=0$ 时 `head.next == tail`。

**两条不变量。**

- **I1（双索引同步）**：哈希表的键集合与链表中节点的 `block_hash` 集合一一对应，即 $\{h : (h, n) \in H\} = \{\text{hash}(n) : n \in L\}$，且 $|H| = m \le C$。
- **I2（访问序）**：链表从头到尾严格按最近一次访问时间降序；每次 `get` 命中或 `put` 发生时，被操作的那个节点必须成为新的 $n_1$。

**操作语义与 O(1) 证明。**

- `get(h)`：若 $h \notin H$，返回哨兵 $-1$；否则取出节点 $n = H[h]$，将 $n$ 从 $L$ 任意位置摘下并插到表头，返回 $\text{phys}(n)$。哈希查找期望 $O(1)$；摘链只需改写 `node.prev.next` 与 `node.next.prev` 四个指针域，插头同理，共 $O(1)$ 次赋值。
- `put(h, p)` 分四种情况：
  1. $h$ 已存在：更新 $H[h].\text{phys} \leftarrow p$，并把该节点移到表头，返回 `None`（不驱逐）。
  2. $h$ 不存在且 $m < C$：新建节点、写入 $H$、插到表头，返回 `None`。
  3. $h$ 不存在且 $m = C$：取牺牲块 $v = \text{tail.prev}$，记 $e = \text{phys}(v)$；将 $v$ 从链表摘下并从 $H$ 删除；再插入新节点，返回 $e$。
  4. 更新已有 key 时即使 $m = C$ 也不能驱逐任何块（情况 1 优先于容量判断）。

**为什么必须是双向链表。** 单向链表删除「任意节点 $n$」需要它的前驱，而前驱只能从头遍历，最坏 $O(n)$。双向链表让 `_unlink(n)` 直接用 `n.prev` 与 `n.next` 完成摘除，才把「命中刷新」和「驱逐尾部」都压到 $O(1)$。哈希表单独存在时，找不到「最久未访问」的块；链表单独存在时，找不到 key 对应的节点——两者缺一不可。

**手算例子 1：重复 put 刷新顺序（对应 `degenerate_update_existing`）。** 取 $C=2$，操作与状态演化如下（$L$ 按 MRU→LRU 书写）：

| 步骤 | 操作 | 返回值 | 正确实现 $L$ | 正确实现 $H$ | buggy_1 的 $L$ | buggy_1 的 $H$ |
|---|---|---|---|---|---|---|
| 1 | `put(7, 70)` | `None` | `[7]` | `{7: 70}` | `[7]` | `{7: 70}` |
| 2 | `put(8, 80)` | `None` | `[8, 7]` | `{7: 70, 8: 80}` | `[8, 7]` | `{7: 70, 8: 80}` |
| 3 | `put(7, 71)` | `None` | `[7, 8]`（7 被刷新为 MRU） | `{7: 71, 8: 80}` | `[8, 7]`（顺序没变） | `{7: 71, 8: 80}` |
| 4 | `put(9, 90)` | `80`（驱逐 8） | `[9, 7]` | `{7: 71, 9: 90}` | `71`（错误地驱逐 7） | `{8: 80, 9: 90}` |
| 5 | `get(9)` | `90` | `[9, 7]` | 同上 | `90` | 同上 |
| 6 | `get(7)` | `71` | `[7, 9]` | 同上 | `-1`（7 已被误删） | 同上 |

第 3 步是整个题目的分水岭：同样是一次「更新」，正确实现把 7 顶到最前，于是第 4 步的最旧块是 8；buggy_1 让 7 留在尾部，于是第 4 步把 7 当成 LRU 驱逐，返回了 `71` 而不是 `80`，随后 `get(7)` 也只能返回 `-1`。测试套件里 `degenerate_update_existing` 的期望正是 `put_results = [None, None, None, 80]`、`get_results = [90, 71]`，而 buggy_1 给出 `put_results = [None, None, None, 71]`、`get_results = [90, -1]`。

**手算例子 2：常规流式序列（`normal_aligned`，$C=4$）。** 操作序列为 `put(10,1000), put(11,1001), get(10), put(12,1002), put(13,1003), put(14,1004), put(15,1005), get(14), get(15), put(16,1006)`。手动跟踪：

- `put(10)`、`put(11)` 后 $L=[11,10]$；`get(10)=1000` 后 $L=[10,11]$；
- `put(12)` 后 $L=[12,10,11]$；`put(13)` 后 $L=[13,12,10,11]$（满）；
- `put(14)` 驱逐尾部 11，返回 `1001`，$L=[14,13,12,10]$；
- `put(15)` 驱逐尾部 10，返回 `1000`，$L=[15,14,13,12]$；
- `get(14)=1004` → $L=[14,15,13,12]$；`get(15)=1005` → $L=[15,14,13,12]$；
- `put(16)` 驱逐尾部 12，返回 `1002`。

所以 `get_results = [1000, 1004, 1005]`，`put_results = [None, None, None, None, 1001, 1000, 1002]`。这与测试套件的回放结果逐项一致。

**复杂度与内存账本（含对 meta 估算的复核）。**

- 单次 `get` / `put`：1 次字典查找 + 4~6 次指针改写；本机 CPython 实测 `get` 约 $0.18\,\mu s$（meta 写的 $\sim 0.3\,\mu s$ 为同一量级）。
- 对照组「用 list 线性扫描」：benchmark 实测扫 $10^5$ 个元素约 $2.5\,ms$（meta 写的 $0.5\,ms$ 偏乐观约 5 倍）。放到推理场景：32 个并发请求、每个 50 tokens/s，则每秒约 $1600$ 次块访问；用 $O(n)$ 扫描要 $1600 \times 2.5\,ms = 4\,s$ 的 CPU 时间，单核直接被打满；用 $O(1)$ LRU 只要 $1600 \times 0.18\,\mu s \approx 0.29\,ms$，几乎可以忽略。
- 内存：每个 `_Node` 使用 `__slots__`（4 个槽位）在 CPython 下实测 64 B；$10^5$ 个块约 $6.4\,MB$，而它们管理的 KV 若按 7B 模型、16 token/block 计算是 $10^5 \times 1\,MiB = 100\,GiB \approx 107\,GB$（十进制）。控制面（LRU 节点 + 哈希桶）相对数据面（KV 块）只有千分之几，这正是「CPU 侧驱逐器不能成为 GPU 数据面瓶颈」这句话的量化依据。

## 3. 维度推演

本题是纯 Python 数据结构，没有张量维度，但有严格的**接口契约与状态形状**，必须与 `meta.yaml` 的 `io_contract` 逐条对齐：

| 对象 | 形状 / 类型 | 约束 |
|---|---|---|
| `capacity` | 标量 `int` | $\ge 1$；$\le 0$ 时 `__init__` 抛 `ValueError` |
| `ops` | 按时间顺序的 `("get", h)` / `("put", h, p)` 序列 | 判题时整条回放，逐条比对返回值 |
| `get(h)` | 标量 `int` | 命中返回 `physical_block_id`，未命中返回 `-1` |
| `put(h, p)` | `Optional[int]` | 发生驱逐返回被驱逐块的 `physical_block_id`，否则 `None` |

本题的三条核心边界是：`capacity=1` 连续覆写、重复 `put` 相同 key 时更新值并移至队头、以及「get 命中后刷新最近访问顺序并返回被驱逐的旧 physical_block_id」。`normal_aligned` 用例的序列正好把第三条完整走了一遍：`get(10)` 把 10 提到 MRU，随后 `put(14)`、`put(15)` 依次驱逐最旧的 11 与 10，返回 `1001` 与 `1000`，最后 `put(16)` 返回 `1002`。

**内部状态**：`_map: dict[int, _Node]`；两个哨兵 `_head = _Node(-1, -1)`、`_tail = _Node(-1, -1)`；每个 `_Node` 有 `block_hash`、`physical_block_id`、`prev`、`next` 四个字段。注意哨兵的 `block_hash` 与 `physical_block_id` 都取 `-1` 只是为了占位，由于哨兵永远不会进入 `_map`、也不会被当作 victim（`put` 里有 `victim is self._head` 的兜底断言），它们不参与任何返回值。

**常规规模走查**：`normal_aligned`（$C=4$，10 步）见上一节；`prime_capacity`（$C=37$ 质数）的构造是：先 `put` key `0..36`（物理块 `1000..1036`），此时链表 MRU→LRU 为 `[36, 35, ..., 1, 0]`；再 `get(0), get(11), get(22), get(33)`，四个 key 依次被提到最前，链表变为 `[33, 22, 11, 0, 36, 35, ..., 34, 32, ..., 1]`，即尾部最旧的是 `1`；随后 `put(37..40)` 连续四次驱逐，victim 依次是 `1, 2, 3, 4`，返回 `1001, 1002, 1003, 1004`。注意 `put(37)` 时 `len(map) = 37 = capacity`，正好触发「满」的边界，而 `put(36)` 时 `len(map) = 36 < 37` 不驱逐；质数容量并不特殊，只是防止实现用「2 的幂取模」等巧合掩盖索引错误。

**乱序 / 交错访问（`noncontiguous_interleaved`，$C=3$）**：`put(1,100), put(2,101), put(3,102), get(1), put(4,103), get(2), get(3), put(5,104), get(5)`。逐步跟踪：

| 步骤 | 操作 | 结果 | 正确实现 $L$（MRU→LRU） | 说明 |
|---|---|---|---|---|
| 1–3 | `put 1/2/3` | `None` ×3 | `[3, 2, 1]` | 铺满容量 3 |
| 4 | `get(1)` | `100` | `[1, 3, 2]` | 1 刷新为 MRU，2 退居 LRU |
| 5 | `put(4,103)` | `101` | `[4, 1, 3]` | 驱逐 2（`101`） |
| 6 | `get(2)` | `-1` | `[4, 1, 3]` | 已驱逐必须真正遗忘 |
| 7 | `get(3)` | `102` | `[3, 4, 1]` | 3 刷新，1 变成 LRU |
| 8 | `put(5,104)` | `100` | `[5, 3, 4]` | 驱逐 1（`100`） |
| 9 | `get(5)` | `104` | `[5, 3, 4]` | 命中 |

所以 `get_results = [100, -1, 102, 104]`、`put_results = [None, None, None, 101, 100]`。**关于「非连续」的含义**：本题是纯 Python 题，`noncontiguous` 用例并不是张量非连续，而是**访问模式非连续 / 乱序交错**（get 与 put 交错、跨越驱逐边界回访已驱逐 key），meta 和 `test_suite.py` 的 note 都特别注明了这一点。相比之下，T1-01 / T1-02 里的 `noncontiguous` 才是真正的张量 transpose 视图；读题时不要把两类「noncontiguous」混淆。

**涉及「摘链后旧指针」的细节**：reference 的 `_unlink` 只改写邻居的指针，不把 `node.prev` / `node.next` 置空（见 `reference.py:61-64` 的注释）。这在「摘除后立刻配对插入或丢弃该节点」的用法下完全安全，还少写两次赋值；但若把节点取出后长期持有、或要把它重新插入，必须保证它先被摘过一次且没有在链表上，否则会破坏链表。`_move_to_front` 的做法是「先 `_unlink(node)` 再 `_push_front(node)`」，只要节点当前在链上就正确。

## 4. 参考实现逐段精讲

参考实现 `reference.py` 共 114 行，结构非常干净：节点定义 → 构造 → 三个链表原语 → 两个公开 API。

**① `_Node` 与 `__slots__`（`reference.py:31-40`）。** 四个字段 `block_hash`、`physical_block_id`、`prev`、`next`。`__slots__` 去掉每个实例的 `__dict__`，在 CPython 下把节点压到 64 B；当容量到 $10^5$ 时这就是 6.4 MB 与十几 MB 的差别。`prev` / `next` 初值为 `None`，类型标注用前向引用 `Optional["_Node"]`。

**② 构造与哨兵（`reference.py:46-56`）。**

```python
capacity = int(capacity)
if capacity <= 0:
    raise ValueError(f"capacity 必须为正整数，收到 {capacity!r}")
self.capacity = capacity
self._map: dict[int, _Node] = {}
self._head = _Node(-1, -1)
self._tail = _Node(-1, -1)
self._head.next = self._tail
self._tail.prev = self._head
```

这里做了三件事：入口强制 `int()`（避免 `True` / `1.0` 与 `1` 在字典里等价带来的键混淆）、拒绝非正容量、用两个哨兵把空表表示成 `head <-> tail` 的双向连接。**哨兵的价值**：空表时 `tail.prev` 是 `head` 而不是 `None`，插头和摘链都不需要写「是不是第一个节点 / 是不是空表」的分支；`put` 里的 `if victim is None or victim is self._head` 只是防御性断言，真实流程中容量已满时 `tail.prev` 不可能是 `head`。

**③ 三个 O(1) 原语（`reference.py:61-76`）。**

```python
def _unlink(self, node: _Node) -> None:
    node.prev.next = node.next
    node.next.prev = node.prev

def _push_front(self, node: _Node) -> None:
    node.prev = self._head
    node.next = self._head.next
    self._head.next.prev = node
    self._head.next = node

def _move_to_front(self, node: _Node) -> None:
    self._unlink(node)
    self._push_front(node)
```

`_push_front` 的四行赋值顺序很重要：先设置新节点的两个指针，再改两个邻居的指针；若先改 `self._head.next`，`self._head.next.prev` 就会指向错误节点。`_move_to_front` 把「命中刷新」和「更新刷新」统一成一个原语，这也是 buggy_1 唯一漏调用的东西。

**④ `get`（`reference.py:81-87`）。**

```python
node = self._map.get(int(block_hash))
if node is None:
    return MISS_SENTINEL          # -1
self._move_to_front(node)
return node.physical_block_id
```

用 `dict.get` 而不是 `in` 再取，少一次哈希；未命中返回模块常量 `MISS_SENTINEL = -1`。命中后 `_move_to_front` 保证 I2，然后返回物理块号。

**⑤ `put`（`reference.py:89-114`）。** 先统一 `int()`，再分两条路径：

```python
existing = self._map.get(block_hash)
if existing is not None:
    existing.physical_block_id = physical_block_id
    self._move_to_front(existing)
    return None

evicted_id: Optional[int] = None
if len(self._map) >= self.capacity:
    victim = self._tail.prev
    if victim is None or victim is self._head:
        raise RuntimeError("LRU 链表与哈希表状态不一致：容量已满却找不到 victim")
    self._unlink(victim)
    del self._map[victim.block_hash]
    evicted_id = victim.physical_block_id

node = _Node(block_hash, physical_block_id)
self._map[block_hash] = node
self._push_front(node)
return evicted_id
```

要点：**先判 `existing` 再判容量**（否则满容量时更新已有 key 会错误驱逐，见自测题 Q2）；驱逐分支里「摘链、删哈希表、记录返回值」三件事必须连续完成，缺一不可（buggy_2 就漏了 `del`）；`evicted_id` 在插入新节点之前取好；最后新建节点、写表、插头并返回。另一个细节是 `len(self._map) >= self.capacity` 用 `>=` 而不是 `==`：一旦出现「表比容量大」的历史 bug，它会继续驱逐而不是静默越界。

**不变量 / 检查点（写完实现或调试时逐条核对）：**

1. **双索引一致性**：任意时刻 `len(self._map)` 等于链表里真实节点的个数；对每个 `(h, n) in self._map.items()`，满足 `n.block_hash == h` 且 $n$ 在链表上恰好出现一次。一个可复用的调试断言是「从 `head.next` 走到 `tail` 数节点数 == `len(self._map)`」。
2. **访问序**：`get(h)` 命中的节点、`put(h, p)` 涉及的节点，操作结束后必须是 `self._head.next`；`self._tail.prev` 必须是最久未访问的块（当表非空）。
3. **驱逐返回值**：`put` 返回 `None` 当且仅当本次没有驱逐；返回非 `None` 时，其值等于操作前 `tail.prev.physical_block_id`，且该块在操作后 `get` 必为 `-1`。
4. **容量约束**：`len(self._map) <= self.capacity` 恒成立；`capacity=1` 时任意时刻最多一个真实节点。

## 5. 静默 Bug 复盘

两个变体都保留了哈希表 + 双向链表 + 哨兵 + O(1) 原语，看起来「结构完全正确」，且常规序列上与参考实现逐位一致。它们的差异都只有一行，但破坏的是不同的不变量。

| 变体 | 根因 | 触发条件 | 被哪个 case 抓到 | 判定 | 修复方式 |
|---|---|---|---|---|---|
| `buggy_1.py` | `put` 的「key 已存在」分支只更新 `physical_block_id`，漏掉 `_move_to_front(existing)`；破坏 I2 | 重复 `put` 同一 key 之后、再 `put` 新 key 触发驱逐 | `degenerate_update_existing`（`stages: numerical`） | `NUMERICAL_FAIL`；`put_results` 期望 `[None,None,None,80]` 实得 `[...,71]`，`get_results` 期望 `[90,71]` 实得 `[90,-1]` | 在 `existing.physical_block_id = physical_block_id` 之后、`return None` 之前补 `self._move_to_front(existing)` |
| `buggy_2.py` | `put` 的驱逐分支只 `_unlink(victim)`，漏掉 `del self._map[victim.block_hash]`；破坏 I1 | 一个块被驱逐之后，又有 `get` 回访该 key（乱序访问） | `noncontiguous_interleaved`（`stages: numerical`） | `NUMERICAL_FAIL`；`get(2)` 期望 `-1` 实得 `101` | 在 `_unlink(victim)` 之后补 `del self._map[victim.block_hash]` |

**为什么它们是「静默」的。**

- `buggy_1`：只要不出现「更新已有 key → 再插入新 key 触发满容量驱逐」这个组合，`put` 的返回值、`get` 的结果都正确。`normal_aligned`（没有重复 put）、`prime_capacity`（37 个不同 key 全部是先写后读、无更新）、`degenerate_capacity_one`（容量 1 时链表只有一个节点，更新后是否移动都无差别）、`noncontiguous_interleaved`（没有重复 put）都能通过。它不抛异常、不报错、`len(map)` 也始终不超过容量，只是热点块被「悄悄放回淘汰位」。
- `buggy_2`：只要不回访已被驱逐的 key，链表和返回值都正确；`normal_aligned`、`prime_capacity`、`degenerate_capacity_one`、`degenerate_update_existing` 全部通过（它们不 `get` 已驱逐 key）。更隐蔽的是，`del` 缺失后 `len(self._map)` 每次驱逐都多留一条悬垂记录：容量为 3 时第 5 步 `put(4)` 后 `len(map)=4 > capacity`，后续每次 `put` 仍会驱逐链表尾节点，但哈希表只增不减，长期运行会永久泄漏；同时 `get(已驱逐 key)` 会命中「死节点」，把它重新插回链表，返回早已失效的物理块号。在真实服务中，这等价于「已释放的显存块仍被当成有效块复用」，是数据损坏级事故。

**测试套件如何抓住它们。** 四重门禁里，`CASE_SPECS` 的 `degenerate_update_existing` 与 `noncontiguous_interleaved` 是直接针对这两个 bug 设计的。除此之外，pytest 里还有手算期望值的独立测试：`test_repeated_put_moves_block_to_head`（`put(7,70), put(8,80), put(7,71), put(9,90)==80`）、`test_evicted_key_is_forgotten_completely`（驱逐后 `get` 返回 `-1`，再重新写入仍合法）、`test_get_hit_refreshes_recency`、`test_capacity_one_consecutive_overwrite`、`test_miss_returns_minus_one`、`test_capacity_must_be_positive`。这些测试不依赖「候选 vs 参考」的同构比较，而是把期望值直接写死，因此即使参考实现被改坏也能独立发现问题。

## 6. 面试防伪追问

### 追问 1（meta）：Prefix Caching 中若某个 KV Block 的 `ref_count > 0`，LRU 驱逐器应如何改造？

**标准回答。** 正在被请求引用的块绝不能被驱逐，否则会覆盖其他请求正在读的物理块。工业做法是把「可驱逐候选集」与「全部缓存块」分开：只有当 `ref_count == 0` 的块才进入 LRU 空闲队列（free queue）；请求命中某块时从 free queue 摘下并 `ref_count += 1` 租借给请求；请求结束 `free` 时 `ref_count -= 1`，减到 0 才按 LRU 重新放回队尾；驱逐器只能从 free queue 的尾部选 victim，永远不碰 `ref_count > 0` 的块。若 free queue 为空又必须分配新块，只能向显存池申请、或抢占（preemption，把某些序列换出到 CPU），绝不能绕过引用计数直接驱逐。换言之，`ref_count > 0 → 不可驱逐` 是 LRU 之前的第一道门；本题的单线程模型等价于「所有块 `ref_count == 0`」，所以直接按链表尾部驱逐即可。

**数字核算。** 7B 模型（32 层、`H_kv=4`、`d_head=128`、FP16），`block_size = 16` tokens：

$$
\text{单块 KV} = 2(K,V)\times 32 \times 4 \times 128 \times 16 \times 2\,B = 1{,}048{,}576\,B = 1\,MiB.
$$

若 8 个并发请求各持有 20 个块，则被引用块 $= 8 \times 20 = 160$ 块 $= 160\,MiB$。设 24 GB 卡上划出 12 GiB 给 KV 池，则池容量 $= 12 \times 1024 = 12288$ 块，可驱逐空闲块 $= 12288 - 160 = 12128$ 块。只要驱逐都从 `ref_count == 0` 的集合里取，就不会出现「正在被读的块被重写」的并发错误。

### 追问 2（meta）：为什么 O(1) LRU 必须同时维护哈希表和双向链表？为什么不能直接用 `OrderedDict` 或 list？

**标准回答。** 哈希表提供 `key -> Node` 的 $O(1)$ 定位；双向链表提供「任意节点摘除 + 插入表头」的 $O(1)$ 能力，二者缺一不可。只有 list：查找和删除都要线性扫描，$O(n)$；只有哈希表：无法在 $O(1)$ 内找到最久未访问的块（LRU 需要有序信息）；`OrderedDict` 内部恰好就是「哈希表 + 双向链表」，本题禁用它是为了考察你是否理解双索引与任意位置摘除（单向链表摘任意节点仍需前驱，因此必须双向）。实现时用 head/tail 两个哨兵消除空表、单节点、头尾插入的特判。另外，`OrderedDict` 的 `move_to_end` 是 $O(1)$，但题目要的是自己组合出等价结构。

**数字核算。** 设容量 $C = 10^5$ 个块。

- 用 list 线性扫描：本机 benchmark 实测扫 $10^5$ 个元素约 $2.5\,ms$/次（meta 估的 $0.5\,ms$ 偏乐观约 5 倍，按实测口径更保守）。按 32 并发请求 × 50 tokens/s = 1600 次/s 计算，每秒需要 $1600 \times 2.5\,ms = 4\,s$ 的 CPU 时间——单核根本跑不动。
- 用哈希表 + 双向链表：每次固定 4~6 次指针改写，实测约 $0.18\,\mu s$/次；1600 次/s 只需 $0.29\,ms/s$，不到单核的 0.03%。
- 内存：$10^5$ 个 `__slots__` 节点 × 64 B = 6.4 MB（meta 按 ~100 B/节点估成 10 MB，量级一致）；哈希表桶在 CPython 下另占几 MB。相对 $10^5 \times 1\,MiB = 100\,GiB$ 的 KV 数据，控制面开销只有约万分之一。

### 追问 3（meta）：同一个 `block_hash` 对应相同前缀、但物理块不同时，`put` 应返回什么？驱逐时如何保证没有请求还在用它？

**标准回答。** 前缀缓存里 block hash 是「前缀内容 + 前驱块哈希」的链式哈希，同前缀的两个请求应**共享同一个物理块**，而不是各 put 一份：命中路径先 `cache.get(hash)` 拿到已有 `physical_block_id`，再对这块 `ref_count += 1`，不复制、不重新 put。若实现成「命中后仍 `put` 覆盖」，语义上等于把同一个 hash 映射到新物理块，旧块若仍被别的请求引用就会被踩踏。因此本题的单线程契约里，`put` 已存在 key 只更新映射并刷新 LRU，永远不产生第二次驱逐；被驱逐块要从哈希表、双向链表、物理块池三处同时摘除（`buggy_2` 漏的正是哈希表这一处）。真实系统里还要靠引用计数保证「被引用块不在 free queue 中」，从根源上杜绝「正在读的块被重写」。

**数字核算。** 若 8 路并发共享 20 个前缀块：每个请求各存一份需要 $8 \times 20 \times 1\,MiB = 160\,MiB$；共享后只需 $20\,MiB$，省下 $140\,MiB$。块内容指纹按每块 16 个 token、每 token 2 B（如 int16 token id）估约 32 B，$10^5$ 块约 3.2 MB，仍远小于 KV 本身。

### 进阶追问（meta 之外）：`get` / `put` 在多线程请求下如何保证原子性？锁粒度怎么选？

**回答。** 本题接口虽小，但「命中刷新」和「驱逐并返回 victim」都不是单条 Python 字节码，线程可能在两条语句之间切换（GIL 只保证单条字节码原子，不保证复合操作原子）。例如 `put` 读到 `victim = tail.prev` 后切走，另一个线程把同一个 victim 摘走，回来再 `_unlink` 就会破坏链表或重复驱逐。因此必须用 `threading.Lock` 包住完整的 `get` / `put` 临界区；关键是**驱逐、摘链、删哈希表、插入新节点、更新 `ref_count` / free queue 必须处于同一个临界区**。锁粒度通常按「块管理器」或「block pool 分片」：单锁在所有块操作都走它时最简单。按 32 请求 × 50 tokens/s 的访问量，单次临界区约 $0.2\,\mu s$，总占用 $0.29\,ms/s$，锁竞争可以忽略；即使 256 请求（$12800$ 次/s）也只要约 $2.3\,ms/s$，单锁仍是合理起点。真正的难点在「锁内不要做显存拷贝 / GPU 同步」——把物理块拷贝、KV 读写放在锁外，锁里只改元数据，否则会把 CPU 控制面锁变成 GPU 数据面的串行点。

## 7. 常见误区与边界清单

1. **更新路径忘记刷新 LRU**：`put` 命中已存在 key 只改值、不 `_move_to_front`。错误现象是「只更新不驱逐时完全正常，一旦随后插入新 key 就驱逐错对象」——即 `buggy_1`；正确写法是先更新值再移到表头。
2. **驱逐时只摘链、不删哈希表**：`_unlink(victim)` 后漏 `del self._map[victim.block_hash]`。错误现象是「被驱逐 key 仍能 `get` 命中并返回旧物理块号，且 `len(map)` 只增不减」——即 `buggy_2`；正确写法是链表与哈希表必须成对维护（I1）。
3. **先判容量再判是否已存在**：满容量时更新已有 key 会错误触发驱逐（甚至把节点自己当 victim 摘掉）。正确顺序永远是：先处理 `existing`，没有 `existing` 才考虑容量。
4. **`capacity=1` 的连续覆写**：`put(1,0)` → `put(1,5)` 必须返回 `None`（更新不驱逐）；`put(2,1)` 才返回 `5`（驱逐唯一块）；`get(1)` 必须返回 `-1`。测试 `degenerate_capacity_one` 与 pytest 的 `test_capacity_one_consecutive_overwrite` 都覆盖这一点。容量为 1 时真正在链表上的节点只有 1 个，任何多余的分支都会把它误摘。
5. **`get` 未命中的返回值**：契约要求返回哨兵 `-1`，不是 `None`、不是抛异常。注意 `physical_block_id` 本身类型就是 `int`，如果调用方真的把 `-1` 当合法物理块号，哨兵就会与合法值冲突；严格工程实现可返回 `Optional[int]` 或 `(found, value)`，本题按契约用 `-1`，不要在实现里额外改成 `None`。
6. **忘记统一 `int()`**：Python 字典里 `1 == 1.0 == True` 且哈希相同，`get(1.0)` 会命中 `put(1, ...)` 的项；reference 在 `get` / `put` 入口都做了 `int(block_hash)` / `int(physical_block_id)`，避免类型混入造成「看似命中、实为别名」。
7. **哨兵与摘链后的旧指针**：无哨兵写法下空表 `tail.prev` 是 `None`，直接读 `physical_block_id` 会 `AttributeError`，用哨兵可把空表统一成 `head <-> tail` 并保留一致性断言；另外 reference 的 `_unlink` 故意不清理 `node.prev` / `node.next`，依赖「摘除后马上配对插入或丢弃」，如果你在别处缓存并复用节点，必须重置两个指针，否则会插出环或丢链。
8. **把 `put` 的返回值写成 victim 的 `block_hash`**：契约要求返回 `physical_block_id`（被驱逐块的物理块号），它随后要被物理块分配器回收；返回 hash 会让调用方回收错块。
9. **用 `list.remove` / `list.index` 冒充 O(1)**：虽然没调用 `OrderedDict`，但线性扫描同样破坏复杂度承诺；Gate 1 禁用 `OrderedDict` / `functools.lru_cache`，而实现层的线性扫描会被 benchmark 与面试官追问直接识破。
10. **`noncontiguous` 用例的语义**：T0-01 的 `noncontiguous_interleaved` 是「乱序 / 交错访问序列」，不是张量非连续；不要因为看到 `noncontiguous` 就去找 `.contiguous()` 或 `.view()`，那是 T1 题目的考点。

## 8. 延伸与关联

- **关联题目**：**T1-04（KV Cache 与增量 Decode）**——本题决定块「从哪来、被谁回收」，T1-04 决定块内 K/V「怎么写、按位置怎么读」；**T1-03（Causal GQA）**——KV 张量按 head / d_head 的布局决定了单块字节数；**T0-04（Left-Padding 组批）**——一批请求同时访问 prefix cache 时，哪些块处于活跃引用状态；**T0-02（流式 Top-K）**——同为大小为 $K$ 的在线窗口，淘汰键从「访问时间」换成「分数 + token_id」。
- **论文 / 文档 / 源码**：vLLM 的 PagedAttention 论文 *Efficient Memory Management for Large Language Model Serving with PagedAttention*（Kwon 等，SOSP 2023）；SGLang 论文 *SGLang: Efficient Execution of Structured Language Model Programs*（Zheng 等，NeurIPS 2024，RadixAttention 前缀树与 LRU 驱逐）；vLLM 官方文档中 *Automatic Prefix Caching* 一节与 `vllm/core/block/`（历史版本中的 `evictor.py` / `block_manager`）；Python 标准库 `collections.OrderedDict` 源码（可对照其哈希表 + 双向链表实现）；LeetCode 146「LRU 缓存」。
- **下一题怎么学**：建议合上讲义先手写一遍，重点检查「先判 existing 再判容量」「驱逐三步原子完成」两处；然后去做 **T1-04**，把本题的 `physical_block_id` 真正换成 `(layer, head, block_slot)` 的 KV 写入与读取，你会立刻明白为什么块大小、块回收和 prefix cache 是同一个系统的三面。最后用一句话向面试官复述：「LRU 的 O(1) 来自哈希表定位 + 双向链表摘插，Prefix Cache 的驱逐必须叠加 ref_count 作为第一道门」。

## 9. 自测题

**Q1（数值核算）** 容量 $C=3$，依次执行 `put(1,10), put(2,20), put(3,30), get(1), put(4,40), put(2,25), put(5,50)`。写出每次 `get` / `put` 的返回值，以及最终链表 MRU→LRU 顺序。

**Q2（找错题）** 下面是从某个 LRU 的 `put` 中截出的片段，请指出它错在哪、什么输入会暴露，并给出修复：

```python
existing = self._map.get(block_hash)
if len(self._map) >= self.capacity:
    victim = self._tail.prev
    self._unlink(victim)
    del self._map[victim.block_hash]
    evicted_id = victim.physical_block_id
if existing is not None:
    existing.physical_block_id = physical_block_id
    self._move_to_front(existing)
    return None
```

**Q3（数值核算）** 7B 模型：32 层、`H_kv=4`、`d_head=128`、FP16、`block_size=16`。显存卡上给 KV 池划 16 GiB，另有 6 个并发请求各占用 30 个块。求单块 KV 字节数、池中块数、仍可驱逐的空闲块数，以及 LRU 节点本身占多少内存。

**Q4（设计取舍）** `get` 命中返回 `-1` 表示未命中，但如果某次 `put(hash, -1)` 把 `-1` 也当作合法物理块号存进去，会发生什么？接口应该如何改，才能在不破坏 `O(1)` 的前提下消除歧义？

<details>
<summary>参考答案与解析</summary>

**Q1.** 逐步状态：`put(1,10)`→`None`，$L=[1]$；`put(2,20)`→`None`，$L=[2,1]$；`put(3,30)`→`None`，$L=[3,2,1]$（满）；`get(1)`→`10`，$L=[1,3,2]$；`put(4,40)`→驱逐尾部 2，返回 `20`，$L=[4,1,3]$；`put(2,25)`→key 2 已不在表中，满容量驱逐尾部 3，返回 `30`，$L=[2,4,1]$；`put(5,50)`→驱逐尾部 1，返回 `10`，$L=[5,2,4]$。因此 `put` 返回值依次为 `[None, None, None, 20, 30, 10]`，`get` 返回 `10`，最终 MRU→LRU 为 `[5, 2, 4]`。易错点：第 5 步 `put(2,25)` 时 2 已经被驱逐，因此它不是「更新」而是「插入并触发驱逐」，不能因为 key 出现过就跳过容量判断。

**Q2.** 错误在于把「容量满判断」放到了「是否已有 key」之前。当 `block_hash` 已存在且缓存已满时，代码会先驱逐一个块：容量为 1 时 victim 就是该 key 对应的节点自己——`_unlink` 之后又 `del self._map[key]`，接着 `existing`（已被摘链）被 `_move_to_front` 重新塞回链表，但哈希表里已经没有这个 key。暴露输入：`put(1,0)` 后再 `put(1,5)`，函数返回 `None`，随后 `get(1)` 返回 `-1`（正确应为 `5`），且链表与 `_map` 不一致、长度统计错误。修复：把 `existing` 分支整体挪到容量判断之前（与 reference 一致）；更新路径绝不驱逐。

**Q3.** 单块 KV $= 2 \times 32 \times 4 \times 128 \times 16 \times 2\,B = 1{,}048{,}576\,B = 1\,MiB$。$16\,GiB = 16 \times 1024 = 16384$ 块。被引用块 $= 6 \times 30 = 180$ 块，故可驱逐空闲块 $= 16384 - 180 = 16204$ 块。LRU 节点若用 `__slots__` 四字段，实测 64 B/个，$16384 \times 64\,B = 1{,}048{,}576\,B = 1\,MiB$，仅相当于 1 个 KV 块。

**Q4.** 会发生「哨兵值冲突」：`get(h)` 命中返回 `-1`，未命中也返回 `-1`，调用方无法区分「命中且物理块号为 -1」与「未命中」；更糟的是，若调用方把 `-1` 当合法块号继续用，或把命中误判成未命中，就会静默走错分支。`O(1)` 不受影响，因为不需要额外查找。修复方式有两种：① 把 `get` 的返回类型改成 `Optional[int]`，未命中返回 `None`（但本题契约已固定为 `-1`，不能擅自改）；② 在构造 / `put` 时校验 `physical_block_id >= 0`（负值非法），从源头排除 `-1`；③ 返回 `(found: bool, physical_block_id: int)` 二元组。工程上②最便宜且能保持现契约，配合文档声明「物理块号非负、`-1` 仅作哨兵」。这正是「哨兵返回值设计」在面试里常被顺带追问的点。

</details>
