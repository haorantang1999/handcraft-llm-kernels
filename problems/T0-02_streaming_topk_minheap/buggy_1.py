"""T0-02 · 静默 Bug 变体 1：sift_down 只比较左子节点，漏掉右子节点更差的情况。

这是一份"看起来完全正确"的手写流式 Top-K：最小堆、sift_up、堆顶替换、弹出反转
一应俱全，k=1 / k=2 以及堆里只有一个子节点的场景下输出与参考实现逐位一致，
不报错、不告警。

唯一缺陷在 _sift_down：选出待交换子节点时只看了 left = 2*i+1，没有比较
right = 2*i+2。当右子节点比左子节点更差（更小）时，堆顶会被换成一个并非全局
最差的元素，最小堆性质被静默破坏：
  - 堆顶不再是"当前 Top-K 最差候选"，后续 _heap_replace_root 的替换判断
    会误杀本该保留的高分候选；
  - 最终 heappop 弹出的顺序也不再单调，反转后顺序错误。

根因：二元堆下沉必须比较"两个"子节点，单边比较只在完全二叉树退化成链时恰好正确。
"""

from __future__ import annotations


def _is_worse(left: tuple[float, int], right: tuple[float, int]) -> bool:
    """left 是否比 right 更差（分数低者更差；并列时 token_id 大者更差）。"""
    if left[0] != right[0]:
        return left[0] < right[0]
    return left[1] > right[1]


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
        # BUG：只看了左子节点 left，漏掉右子节点 right = left + 1 可能更差的情况。
        child = left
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
