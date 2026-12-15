from collections import Counter

def minWindow(s, t):
    # 核心思路：滑动窗口加计数。need 记录 t 中每个字符的需求次数，
    # formed 统计当前窗口内已满足出现次数的字符种类数。
    # 关键步骤：右指针扩张窗口直至 formed 达标，再收缩左指针寻找更短
    # 覆盖子串并更新最优解；移动左指针时同步回退计数。
    # 复杂度：时间 O(len(s)+len(t))，空间 O(|字符集|)。
    if not t:
        return ""
    need = Counter(t)
    window = Counter()
    formed = 0
    required = len(need)
    left = 0
    ans_l, ans_len = -1, len(s) + 1
    for right, ch in enumerate(s):
        window[ch] += 1
        if ch in need and window[ch] == need[ch]:
            formed += 1
        while formed == required and left <= right:
            if right - left + 1 < ans_len:
                ans_l, ans_len = left, right - left + 1
            window[s[left]] -= 1
            if s[left] in need and window[s[left]] < need[s[left]]:
                formed -= 1
            left += 1
    return "" if ans_l == -1 else s[ans_l:ans_l + ans_len]
