"""T0-02 · 静默 Bug 变体 2：相同分数未做二级 tie-breaker 比较，输出顺序不确定。

这是一份"看起来完全正确"的手写流式 Top-K：最小堆、sift_up、两个子节点的
sift_down、堆顶替换、弹出反转全部到位。在分数两两互异的输入上，它与参考实现
逐位一致，不报错、不告警。

唯一缺陷在 _is_worse：只比较了 score，没有在分数相等时用 token_id 做第二级
比较。后果有两层：
  1. 流式淘汰阶段：当堆顶候选与新候选分数相同时，判断为"新候选不更差"而丢弃，
     究竟保留哪个 token 完全取决于到达顺序，而不是契约要求的 token_id 升序；
  2. 输出阶段：分数并列的候选之间的 heappop 顺序由堆内部布局决定，反转后
     并列项的先后顺序与 token_id 升序不符。
在大量 logits 被采样到相同值（fp16 下极常见）的流式筛选里，这会让输出不可复现。

根因：排序键缺少二级 tie-breaker（score 相同时按 token_id 升序）。
"""

from __future__ import annotations


def _is_worse(left: tuple[float, int], right: tuple[float, int]) -> bool:
    # BUG：只按 score 比较，分数并列时未用 token_id 打破平局。
    return left[0] < right[0]


def _sift_up(heap: list[tuple[float, int]], index: int) -> None:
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
    heap[0] = item
    _sift_down(heap, 0)


def _heap_pop(heap: list[tuple[float, int]]) -> tuple[float, int]:
    last = heap.pop()
    if not heap:
        return last
    root = heap[0]
    heap[0] = last
    _sift_down(heap, 0)
    return root


def streaming_topk(scores: list[float], token_ids: list[int], k: int) -> list[tuple[float, int]]:
    """流式 Top-K：返回按 (score 降序, token_id 升序) 排列的 [(score, token_id)]。"""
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
        k = len(score_list)

    heap: list[tuple[float, int]] = []
    for score, token in zip(score_list, token_list):
        item = (score, token)
        if len(heap) < k:
            _heap_push(heap, item)
        elif _is_worse(heap[0], item):
            _heap_replace_root(heap, item)

    ordered: list[tuple[float, int]] = []
    while heap:
        ordered.append(_heap_pop(heap))
    ordered.reverse()
    return ordered
