def topKFrequent(nums, k):
    # 算法思路: 哈希表统计频率后, 按频率降序、数值升序排序, 取前 k 个。
    # 关键点: 排序键为负频率加数值, 保证相同频率下的输出顺序确定。
    # 时间复杂度 O(n log n), 空间复杂度 O(n)。
    from collections import Counter
    cnt = Counter(nums)
    # 按 (-频率, 数值) 排序，保证确定性顺序
    items = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    return [v for v, _ in items[:k]]
