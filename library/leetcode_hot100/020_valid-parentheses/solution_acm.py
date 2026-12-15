import sys

def main():
    # 核心思路：栈匹配括号，遇右括号时校验栈顶是否为对应左括号。
    # 易错点：栈空遇右括号输出 false；结束后栈非空同样输出 false。
    # 时间复杂度 O(n)，空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    st = []
    pairs = {')': '(', ']': '[', '}': '{'}
    for ch in s:
        if ch in pairs:
            if not st or st[-1] != pairs[ch]:
                print('false')
                return
            st.pop()
        else:
            st.append(ch)
    print('true' if not st else 'false')

if __name__ == "__main__":
    main()
