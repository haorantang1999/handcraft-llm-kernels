def coinChange(coins, amount):
    # 算法思路：完全背包动态规划。dp[i] 表示凑成金额 i 所需的最少硬币数，
    # 转移方程 dp[i] = min(dp[i - c] + 1)，硬币可重复使用。
    # 关键点：dp[0] 初始化为 0，其余初始化为大数 INF 表示不可达；
    # 若最终 dp[amount] 仍为 INF 说明无法凑出，返回 -1。
    # 时间复杂度 O(amount * 硬币种类数)，空间复杂度 O(amount)。
    INF = 10 ** 9
    dp = [INF] * (amount + 1)
    dp[0] = 0
    for i in range(1, amount + 1):
        for c in coins:
            if c <= i:
                dp[i] = min(dp[i], dp[i - c] + 1)
    return dp[amount] if dp[amount] < INF else -1
