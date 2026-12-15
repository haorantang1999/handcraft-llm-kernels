"""T0-02 · 官方参考实现：手写最小堆实现流式 Top-K Token 筛选。

工业级设计要点
--------------
1. **流式 O(V·log K) 而非全排序 O(V·log V)**：维护一个大小最多为 K 的最小堆，
   堆顶是"当前 Top-K 里最差的那个候选"。每个新元素只和堆顶比较一次，
   比堆顶好才替换，否则直接丢弃（这是流式筛选的核心剪枝）。
2. **堆序语义 = "谁更差谁靠上"**：定义 worse(a, b) 为
       a.score < b.score 或 (a.score == b.score 且 a.token_id > b.token_id)
   即分数低者更差；分数相同时 token_id 大者更差（这样最终 tie-break 才能按
   token_id 升序输出）。最小堆的堆顶就是"将被优先淘汰"的元素。
3. **不使用 heapq / sorted / torch.topk / np.argpartition**：堆的 sift_up、
   sift_down、push、replace、pop 全部手写。
4. **弹出顺序即答案**：堆里存活的就是 Top-K 集合；依次 heappop 得到的是
   从最差到最好的顺序，反转后即 score 降序、tie 时 token_id 升序。
5. k > V 时等价于 k = V：全部元素入堆后弹出并反转，返回全部词表并按同一规则排序；
   k <= 0 安全退化返回空列表；scores / token_ids 长度不一致抛 ValueError。
"""

from __future__ import annotations


def _is_worse(left: tuple[float, int], right: tuple[float, int]) -> bool:
    """left 是否比 right 更差（更应被淘汰）。

    分数低者更差；分数相同时 token_id 更大者更差 —— 保证最终输出在分数并列时
    按 token_id 升序，且流式淘汰阶段就能丢弃"并列但 id 更大"的候选。
    """
    if left[0] != right[0]:
        return left[0] < right[0]
    return left[1] > right[1]


def _sift_up(heap: list[tuple[float, int]], index: int) -> None:
    """新元素上浮：只要它比父节点更差，就与父节点交换（最小堆，堆顶最差）。"""
    item = heap[index]
    while index > 0:
        parent = (index - 1) // 2
        if _is_worse(item, heap[parent]):
            heap[index] = heap[parent]
            index = parent
        else:
            break
    heap[index] = item


def _sift_down(heap: list[tuple[float, int]], index: int) -> None:
    """下沉：在两个子节点里选出更差的那个，与当前节点比较，必要时交换。

    注意必须同时比较左右两个子节点 —— 只比较左子节点会漏掉"右子节点更差"的情况，
    导致堆顶不再是全局最差候选，流式淘汰随后就会误杀真正该保留的 Top-K 元素。
    """
    size = len(heap)
    item = heap[index]
    while True:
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
    heap[index] = item


def _heap_push(heap: list[tuple[float, int]], item: tuple[float, int]) -> None:
    heap.append(item)
    _sift_up(heap, len(heap) - 1)


def _heap_replace_root(heap: list[tuple[float, int]], item: tuple[float, int]) -> None:
    """替换堆顶并重新下沉：比"pop + push"少一次 O(log K) 操作。"""
    heap[0] = item
    _sift_down(heap, 0)


def _heap_pop(heap: list[tuple[float, int]]) -> tuple[float, int]:
    """弹出堆顶（最差元素），把末尾元素放到堆顶后下沉修复。"""
    last = heap.pop()
    if not heap:
        return last
    root = heap[0]
    heap[0] = last
    _sift_down(heap, 0)
    return root


def streaming_topk(scores: list[float], token_ids: list[int], k: int) -> list[tuple[float, int]]:
    """流式 Top-K：返回按 (score 降序, token_id 升序) 排列的 [(score, token_id)]。

    参数：
        scores:    长度为 V 的分数列表（可为任意浮点值，含 NaN 以外的值）
        token_ids: 与 scores 逐位对应的 token id 列表（词表下标）
        k:         保留前 k 个；k <= 0 返回 []；k > V 时返回全部 V 个

    返回：
        list[tuple[float, int]]，长度 = min(k, V)
    """
    score_list = [float(score) for score in scores]
    token_list = [int(token) for token in token_ids]
    if len(score_list) != len(token_list):
        raise ValueError(
            f"scores 与 token_ids 长度不一致：{len(score_list)} != {len(token_list)}"
        )

    k = int(k)
    if k <= 0 or not score_list:
        return []
    if k > len(score_list):
        k = len(score_list)  # k 大于词表长度：退化为返回全部元素

    heap: list[tuple[float, int]] = []
    for score, token in zip(score_list, token_list):
        item = (score, token)
        if len(heap) < k:
            _heap_push(heap, item)
        elif _is_worse(heap[0], item):
            # 只有比"当前 Top-K 最差者"更好才替换；否则 O(1) 丢弃。
            _heap_replace_root(heap, item)

    ordered: list[tuple[float, int]] = []
    while heap:
        ordered.append(_heap_pop(heap))
    ordered.reverse()  # heappop 从最差到最好，反转得到 score 降序
    return ordered
