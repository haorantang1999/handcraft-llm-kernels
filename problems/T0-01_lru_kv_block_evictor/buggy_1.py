"""T0-01 · 静默 Bug 变体 1：更新已存在 key 时忘记把节点移动到双向链表头部。

这是一份"看起来很正确"的 LRU 实现：哈希表 + 双向链表、哨兵节点、O(1) 摘链/插头
一应俱全，常规的 put / get / 容量满驱逐序列输出的 physical_block_id 全部正确，
不报错、不告警。

唯一缺陷在 put() 的"key 已存在"分支：只把 node.physical_block_id 更新为新值，
没有调用 _move_to_front(node)。于是这个被重复写入的热点块仍停留在链表旧位置；
当链表满、下一次 put 新 key 需要驱逐 tail.prev 时，驱逐器会错误地把这个热点块
当成 LRU 块清掉，并返回错误的 physical_block_id。

根因：put 更新路径漏掉访问顺序刷新（LRU 语义要求"写 = 访问"）。
"""

from __future__ import annotations

from typing import Optional

MISS_SENTINEL = -1


class _Node:
    __slots__ = ("block_hash", "physical_block_id", "prev", "next")

    def __init__(self, block_hash: int, physical_block_id: int) -> None:
        self.block_hash = block_hash
        self.physical_block_id = physical_block_id
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class LRUKVCache:
    """O(1) 块级 LRU：哈希表负责查找，双向链表负责访问顺序。"""

    def __init__(self, capacity: int) -> None:
        capacity = int(capacity)
        if capacity <= 0:
            raise ValueError(f"capacity 必须为正整数，收到 {capacity!r}")
        self.capacity = capacity
        self._map: dict[int, _Node] = {}
        self._head = _Node(-1, -1)
        self._tail = _Node(-1, -1)
        self._head.next = self._tail
        self._tail.prev = self._head

    def _unlink(self, node: _Node) -> None:
        node.prev.next = node.next  # type: ignore[union-attr]
        node.next.prev = node.prev  # type: ignore[union-attr]

    def _push_front(self, node: _Node) -> None:
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node  # type: ignore[union-attr]
        self._head.next = node

    def _move_to_front(self, node: _Node) -> None:
        self._unlink(node)
        self._push_front(node)

    def get(self, block_hash: int) -> int:
        node = self._map.get(int(block_hash))
        if node is None:
            return MISS_SENTINEL
        self._move_to_front(node)
        return node.physical_block_id

    def put(self, block_hash: int, physical_block_id: int) -> Optional[int]:
        block_hash = int(block_hash)
        physical_block_id = int(physical_block_id)

        existing = self._map.get(block_hash)
        if existing is not None:
            # BUG：原地更新了 physical_block_id，但没有把节点移动到表头。
            # LRU 中"写"同样是访问，热点块应被保活；这里它仍停在旧位置，
            # 下一次容量满驱逐时会被错误地当成 LRU victim 清掉。
            existing.physical_block_id = physical_block_id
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
