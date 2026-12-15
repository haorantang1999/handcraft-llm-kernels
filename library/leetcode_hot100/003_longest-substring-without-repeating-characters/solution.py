def lengthOfLongestSubstring(s):
    # 核心思路：滑动窗口，l 到 r 维护无重复字符的子串区间
    # last 记录每个字符最近一次出现的下标
    # 遇到重复字符时把 l 跳到上次出现位置之后
    # 时间复杂度 O(n)，空间复杂度 O(字符集大小)
    last = {}
    l = 0
    ans = 0
    for r, c in enumerate(s):
        if c in last:
            l = max(l, last[c] + 1)
        last[c] = r
        ans = max(ans, r - l + 1)
    return ans
