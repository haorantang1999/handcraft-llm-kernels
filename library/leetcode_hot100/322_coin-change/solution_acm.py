import sys

def main():
    # 算法思路：完全背包动态规划。dp[i] 表示凑成金额 i 所需的最少硬币数，
    # 转移方程 dp[i] = min(dp[i - c] + 1)，硬币可重复使用。
    # 关键点：dp[0] 初始化为 0，其余初始化为大数 INF；
    # 凑不出时输出 -1。
    # 时间复杂度 O(amount * 硬币种类数)，空间复杂度 O(amount)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    amount = int(data[1])
    coins = list(map(int, data[2:2 + n]))
    INF = 10 ** 9
    dp = [INF] * (amount + 1)
    dp[0] = 0
    for i in range(1, amount + 1):
        for c in coins:
            if c <= i:
                dp[i] = min(dp[i], dp[i - c] + 1)
    print(dp[amount] if dp[amount] < INF else -1)

if __name__ == "__main__":
    main()
