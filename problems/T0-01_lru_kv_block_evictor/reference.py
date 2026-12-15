"""T0-01 · 官方参考实现：O(1) LRU Cache（模拟 PagedAttention Prefix KV Cache 块驱逐器）。

工业级设计要点
--------------
1. **哈希表 + 双向链表**双索引：哈希表负责 `block_hash -> Node` 的 O(1) 定位，
   双向链表负责"任意节点 O(1) 摘下 + 插入表头"，因此 get / put 都是严格 O(1)。
2. **两个哨兵节点** head / tail：把"空表、单节点、头尾插入/删除"这些边界统一成
   同一种指针改写，消除大量 if 分支，也避免空表时 tail.prev 越界。
3. **链表中永远不存 key 的反向索引的副本**：Node 自身持有 block_hash，驱逐时
   可以直接 `del table[victim.block_hash]`，保证哈希表与链表严格同步（本文件与
   buggy_2 的差异就在这里）。
4. node.prev / node.next 在摘链后仍指向旧邻居，这是链表的常见写法；只要每次摘除
   都与插入配对使用就不会出错，性能上少写 2 次赋值。
5. 纯 Python 数据结构，无张量、无梯度，全部返回 Python int / None。

语义速查
--------
    head 侧 = 最近被 get / put 访问过的 MRU 端
    tail 侧 = 最久未被访问的 LRU 端（驱逐 victim = tail.prev）
    get 未命中 -> -1；put 无驱逐 -> None；put 发生驱逐 -> 被驱逐块的 physical_block_id
"""

from __future__ import annotations

from typing import Optional

#: get 未命中的哨兵返回值（契约要求 int，不能用 None 表示 miss）。
MISS_SENTINEL = -1


class _Node:
    """双向链表节点：同时保存 block_hash / physical_block_id 与前后指针。"""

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
        # 哨兵节点：head 是虚拟 MRU 头，tail 是虚拟 LRU 尾，真实数据夹在两者之间。
        self._head = _Node(-1, -1)
        self._tail = _Node(-1, -1)
        self._head.next = self._tail
        self._tail.prev = self._head

    # ------------------------------------------------------------------
    # 双向链表原语（全部 O(1)）
    # ------------------------------------------------------------------
    def _unlink(self, node: _Node) -> None:
        """把 node 从它当前所在位置摘下（不清理 node 自身的指针）。"""
        node.prev.next = node.next  # type: ignore[union-attr]
        node.next.prev = node.prev  # type: ignore[union-attr]

    def _push_front(self, node: _Node) -> None:
        """把 node 插入到 head 之后，成为新的 MRU 节点。"""
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node  # type: ignore[union-attr]
        self._head.next = node

    def _move_to_front(self, node: _Node) -> None:
        """命中/更新后刷新访问顺序：先摘链，再插到表头。"""
        self._unlink(node)
        self._push_front(node)

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def get(self, block_hash: int) -> int:
        """命中返回 physical_block_id 并刷新 LRU 顺序；未命中返回 -1。"""
        node = self._map.get(int(block_hash))
        if node is None:
            return MISS_SENTINEL
        self._move_to_front(node)
        return node.physical_block_id

    def put(self, block_hash: int, physical_block_id: int) -> Optional[int]:
        """写入块；若触发 LRU 驱逐则返回被驱逐块的 physical_block_id，否则返回 None。"""
        block_hash = int(block_hash)
        physical_block_id = int(physical_block_id)

        existing = self._map.get(block_hash)
        if existing is not None:
            # 同一个 block_hash 再次写入 = 原地更新映射，并刷新为最近访问。
            existing.physical_block_id = physical_block_id
            self._move_to_front(existing)
            return None

        evicted_id: Optional[int] = None
        if len(self._map) >= self.capacity:
            # LRU victim = tail 的前驱；摘链、删哈希表、返回其物理块号三步必须原子完成。
            victim = self._tail.prev
            if victim is None or victim is self._head:  # 理论上不会发生（容量已满）
                raise RuntimeError("LRU 链表与哈希表状态不一致：容量已满却找不到 victim")
            self._unlink(victim)
            del self._map[victim.block_hash]
            evicted_id = victim.physical_block_id

        node = _Node(block_hash, physical_block_id)
        self._map[block_hash] = node
        self._push_front(node)
        return evicted_id
