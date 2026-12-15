"""T0-01 · 静默 Bug 变体 2：驱逐 tail 节点时忘记同步删除哈希表中的旧 key。

这是一份"看起来很正确"的 LRU 实现：摘链、插头、命中刷新、容量满驱逐的返回值
都对，常规流式写入序列（只写新 key、不回头 get 已驱逐 key）下与参考实现逐位一致，
不报错、不告警。

唯一缺陷在 put() 的驱逐分支：`self._unlink(victim)` 之后漏了
`del self._map[victim.block_hash]`。链表上 victim 已经消失，哈希表里却残留
"已驱逐 key -> 已摘链 Node" 的悬垂映射：
  1. 之后 get(已驱逐 key) 会命中残留节点并把死节点重新插回表头，
     返回一个早该失效的 physical_block_id（契约要求返回 -1）；
  2. 内部容量统计 len(self._map) 每驱逐一次就 +1，永久泄漏。

根因：容量腾挪只维护了链表，没有维护哈希表（双索引不同步）。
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
            existing.physical_block_id = physical_block_id
            self._move_to_front(existing)
            return None

        evicted_id: Optional[int] = None
        if len(self._map) >= self.capacity:
            victim = self._tail.prev
            if victim is None or victim is self._head:
                raise RuntimeError("LRU 链表与哈希表状态不一致：容量已满却找不到 victim")
            self._unlink(victim)
            # BUG：漏掉 del self._map[victim.block_hash]。
            # 链表上 victim 已摘除，但哈希表仍保留该 key -> 死节点的悬垂映射，
            # 之后 get(该 key) 会命中死节点并返回已失效的物理块号。
            evicted_id = victim.physical_block_id

        node = _Node(block_hash, physical_block_id)
        self._map[block_hash] = node
        self._push_front(node)
        return evicted_id
