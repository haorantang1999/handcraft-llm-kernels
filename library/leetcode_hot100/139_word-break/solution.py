def wordBreak(s, wordDict):
    # 算法思路：动态规划。dp[i] 表示 s 的前 i 个字符能否由字典单词拼接而成，
    # dp[i] 为真当且仅当存在 j 使 dp[j] 为真且 s[j:i] 在字典中。
    # 关键点：先求字典中最长单词长度 max_len，只需检查长度不超过 max_len 的尾段，
    # 可显著减少枚举；字典转 set 使查找为 O(1)。
    # 时间复杂度 O(n*max_len)，空间复杂度 O(n)。
    words = set(wordDict)
    n = len(s)
    dp = [False] * (n + 1)
    dp[0] = True
    max_len = max((len(w) for w in words), default=0)
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            if dp[j] and s[j:i] in words:
                dp[i] = True
                break
    return dp[n]
