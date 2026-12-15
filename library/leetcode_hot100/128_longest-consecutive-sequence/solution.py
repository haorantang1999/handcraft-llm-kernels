def longestConsecutive(nums):
    # 核心思路：用集合去重并提供 O(1) 的存在性查询
    # 只从连续序列的起点开始向后扩展，避免重复统计
    # 起点判定：x - 1 不在集合中
    # 时间复杂度 O(n)，空间复杂度 O(n)
    s = set(nums)
    best = 0
    for x in s:
        if x - 1 in s:
            continue
        cur = x
        length = 1
        while cur + 1 in s:
            cur += 1
            length += 1
        best = max(best, length)
    return best
