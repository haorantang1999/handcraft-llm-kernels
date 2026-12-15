import sys

def main():
    # 算法思路：动态规划，dp[i][j] 表示从左上角走到 (i,j) 的路径总数
    # 转移方程 dp[i][j] = dp[i-1][j] + dp[i][j-1]，从上边或左边一步到达
    # 第一行与第一列各只有一条路径，需先完成边界初始化
    # 时间复杂度 O(m*n)，空间复杂度 O(m*n)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m, n = int(data[0]), int(data[1])
    dp = [[0] * n for _ in range(m)]
    for i in range(m):
        dp[i][0] = 1  # 第一列只能向下走，路径数为 1
    for j in range(n):
        dp[0][j] = 1  # 第一行只能向右走，路径数为 1
    for i in range(1, m):
        for j in range(1, n):
            dp[i][j] = dp[i - 1][j] + dp[i][j - 1]
    print(dp[m - 1][n - 1])

if __name__ == "__main__":
    main()
