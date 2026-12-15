def numSquares(n):
    # 算法思路：动态规划。dp[i] 表示凑成整数 i 所需的最少完全平方数个数，
    # 转移方程 dp[i] = min(dp[i - j*j] + 1)，其中 j*j <= i。
    # 关键点：完全平方数可重复使用，等价于完全背包；
    # dp[0] 初始化为 0，其余初始化为大数 INF。
    # 时间复杂度 O(n*sqrt(n))，空间复杂度 O(n)。
    INF = 10 ** 9
    dp = [INF] * (n + 1)
    dp[0] = 0
    for i in range(1, n + 1):
        j = 1
        while j * j <= i:
            dp[i] = min(dp[i], dp[i - j * j] + 1)
            j += 1
    return dp[n]
