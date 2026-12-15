import sys

def main():
    # 核心思路：模拟最小栈操作，辅助栈 min_st 同步维护当前最小值。
    # 易错点：pop 需判空，且仅当弹出值等于 min_st 栈顶时同步弹出；
    # top 与 getMin 的结果先收集再逐行输出。
    # 时间复杂度 O(1)（每次操作），空间复杂度 O(n)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    m = int(next(it))
    st = []
    min_st = []
    out = []
    for _ in range(m):
        op = next(it)
        if op == 'push':
            x = int(next(it))
            st.append(x)
            if not min_st or x <= min_st[-1]:
                min_st.append(x)
        elif op == 'pop':
            if st:
                v = st.pop()
                if v == min_st[-1]:
                    min_st.pop()
        elif op == 'top':
            out.append(str(st[-1]))
        else:  # getMin
            out.append(str(min_st[-1]))
    sys.stdout.write('\n'.join(out) + ('\n' if out else ''))

if __name__ == "__main__":
    main()
