def isValid(s):
    # 核心思路：用栈做括号匹配，遇右括号时检查栈顶是否为对应的左括号。
    # 易错点：栈空时遇右括号应直接返回 False；遍历结束后栈必须为空。
    # 时间复杂度 O(n)，空间复杂度 O(n)。
    st = []
    pairs = {')': '(', ']': '[', '}': '{'}
    for ch in s:
        if ch in pairs:
            if not st or st[-1] != pairs[ch]:
                return False
            st.pop()
        else:
            st.append(ch)
    return not st
