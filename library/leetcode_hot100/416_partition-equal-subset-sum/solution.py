def canPartition(nums):
    # 算法思路：等价于 0/1 背包。若能选出若干数凑成总和的一半 target，
    # 则剩余数自然构成另一半，即可等和分割。
    # 关键点：总和为奇数直接返回 False；内层循环必须从大到小遍历，
    # 保证每个数只用一次（避免本轮覆盖影响后续）。
    # 时间复杂度 O(n * target)，空间复杂度 O(target)。
    total = sum(nums)
    if total % 2 == 1:
        return False
    target = total // 2
    dp = [False] * (target + 1)
    dp[0] = True
    for v in nums:
        for s in range(target, v - 1, -1):
            if dp[s - v]:
                dp[s] = True
    return dp[target]
