def subarraySum(nums, k):
    # 核心思路：前缀和加哈希表统计出现次数
    # 子数组和为 k 等价于 pre - k 曾作为前缀和出现过
    # 先查询 pre - k 再更新当前前缀和计数，初始 0 出现一次
    # 时间复杂度 O(n)，空间复杂度 O(n)
    cnt = {0: 1}
    pre = 0
    ans = 0
    for x in nums:
        pre += x
        ans += cnt.get(pre - k, 0)
        cnt[pre] = cnt.get(pre, 0) + 1
    return ans
