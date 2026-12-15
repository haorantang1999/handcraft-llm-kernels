"""T0-01 · O(1) LRU Cache（模拟 Prefix KV Cache 块驱逐器）—— 空白手撕模板。

请在完全不使用 AI 补全的情况下完成实现。只允许修改本文件。

接口契约
--------
    cache = LRUKVCache(capacity)          # capacity 必须是 >= 1 的整数，否则抛 ValueError
    physical = cache.get(block_hash)      # -> int
        命中：该块刷新为"最近访问"（双向链表头），返回它的 physical_block_id；
        未命中：返回哨兵 -1。
    evicted = cache.put(block_hash, physical_block_id)   # -> int | None
        key 已存在：原地更新 physical_block_id 并刷新为最近访问，返回 None；
        key 不存在且缓存已满：按 LRU 顺序驱逐最久未访问的块，
            返回被驱逐块的 physical_block_id（int）；
        key 不存在且缓存未满：直接插入为最近访问，返回 None。

    链表语义：head = 最近被 get / put 过的 MRU 块，tail 前驱 = 最久未访问的 LRU 块。

要求
----
1. get / put 的时间复杂度都必须是 O(1)，禁止用 list 线性扫描。
2. 禁止使用 collections.OrderedDict、functools.lru_cache 等现成 LRU 容器。
3. 必须自己组合"哈希表 + 双向链表"；get 命中后必须真正刷新访问顺序。
4. 发生容量满驱逐时，被驱逐的 key 必须从所有索引结构中彻底清除。
5. get 未命中统一返回哨兵 -1；put 无驱逐时返回 None。
"""

from __future__ import annotations

from typing import Optional


class LRUKVCache:
    """模拟 PagedAttention Prefix KV Cache 的块级 LRU 驱逐器。"""

    def __init__(self, capacity: int) -> None:
        """构造一个容量为 capacity 的空缓存；capacity <= 0 时抛 ValueError。"""
        raise NotImplementedError("T0-01: 请手写 LRUKVCache.__init__")

    def get(self, block_hash: int) -> int:
        """命中返回 physical_block_id 并刷新 LRU 顺序；未命中返回 -1。"""
        raise NotImplementedError("T0-01: 请手写 LRUKVCache.get")

    def put(self, block_hash: int, physical_block_id: int) -> Optional[int]:
        """写入块；若触发 LRU 驱逐则返回被驱逐块的 physical_block_id，否则返回 None。"""
        raise NotImplementedError("T0-01: 请手写 LRUKVCache.put")
