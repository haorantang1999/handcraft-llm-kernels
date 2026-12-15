import sys

def main():
    # 算法思路：动态规划，dp[i][j] 表示 a 前 i 个字符与 b 前 j 个字符的最长公共子序列长度
    # 字符相等则 dp[i][j] = dp[i-1][j-1] + 1，否则取上方与左方的较大值
    # 易错点：下标错位，a[i-1] 对应第 i 个字符
    # 时间复杂度 O(m*n)，空间复杂度 O(m*n)
    lines = sys.stdin.read().splitlines()
    a = lines[0] if lines else ''
    b = lines[1] if len(lines) > 1 else ''
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1  # 字符相等，公共子序列长度加一
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])  # 不相等，继承两侧较大值
    print(dp[m][n])

if __name__ == "__main__":
    main()
