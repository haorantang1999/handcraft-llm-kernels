import sys

def main():
    # 算法思路：动态规划。dp[i] 表示以 s[i] 结尾的最长有效括号子串长度，
    # 只在右括号处递推，分直接配对与跨段配对两种情况。
    # 关键点：跨段配对时要加上匹配左括号之前的 dp 值，注意下标越界。
    # 时间复杂度 O(n)，空间复杂度 O(n)。
    lines = sys.stdin.read().splitlines()
    s = lines[0].strip() if lines else ''
    n = len(s)
    dp = [0] * n
    res = 0
    for i in range(1, n):
        if s[i] == ')':
            if s[i - 1] == '(':
                dp[i] = (dp[i - 2] if i >= 2 else 0) + 2
            elif i - dp[i - 1] - 1 >= 0 and s[i - dp[i - 1] - 1] == '(':
                dp[i] = dp[i - 1] + 2 + (dp[i - dp[i - 1] - 2] if i - dp[i - 1] - 2 >= 0 else 0)
            res = max(res, dp[i])
    print(res)

if __name__ == "__main__":
    main()
