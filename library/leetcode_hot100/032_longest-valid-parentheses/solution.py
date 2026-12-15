def longestValidParentheses(s):
    # 算法思路：动态规划。dp[i] 表示以 s[i] 结尾的最长有效括号子串长度，
    # 只有右括号才可能作为有效子串的结尾，分两种匹配情况递推。
    # 关键点：跨段配对时要把左括号之前的有效长度也接上，
    # 易错点是下标越界，访问 dp 前必须加边界判断。
    # 时间复杂度 O(n)，空间复杂度 O(n)。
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
    return res
