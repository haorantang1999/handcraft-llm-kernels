import sys

def main():
    # 算法思路：动态规划。dp[i] 表示 s 的前 i 个字符能否由字典单词拼接，
    # 转移时枚举最后一段单词 s[j:i]，要求 dp[j] 为真且该段在字典中。
    # 关键点：按字典最长单词长度限制枚举范围，提高效率。
    # 易错点：ACM 输出固定为 true 或 false 小写字符串。
    # 时间复杂度 O(n*max_len)，空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    m = int(data[1])
    word_dict = set(data[2:2 + m])
    n = len(s)
    dp = [False] * (n + 1)
    dp[0] = True
    max_len = max((len(w) for w in word_dict), default=0)
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            if dp[j] and s[j:i] in word_dict:
                dp[i] = True
                break
    print('true' if dp[n] else 'false')

if __name__ == "__main__":
    main()
