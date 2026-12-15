import sys

def main():
    # 算法思路：动态规划，dp[i][j] 表示到达 (i,j) 时的最小路径和
    # 转移方程 dp[i][j] = min(dp[i-1][j], dp[i][j-1]) + grid[i][j]
    # 第一行与第一列路径唯一，需先完成边界初始化
    # 时间复杂度 O(m*n)，空间复杂度 O(m*n)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    m, n = int(data[0]), int(data[1])
    grid = []
    idx = 2
    for _ in range(m):
        grid.append([int(x) for x in data[idx:idx + n]])
        idx += n
    dp = [[0] * n for _ in range(m)]
    dp[0][0] = grid[0][0]
    for j in range(1, n):
        dp[0][j] = dp[0][j - 1] + grid[0][j]  # 第一行只能从左累加
    for i in range(1, m):
        dp[i][0] = dp[i - 1][0] + grid[i][0]  # 第一列只能从上累加
    for i in range(1, m):
        for j in range(1, n):
            dp[i][j] = min(dp[i - 1][j], dp[i][j - 1]) + grid[i][j]
    print(dp[m - 1][n - 1])

if __name__ == "__main__":
    main()
