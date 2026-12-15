import sys

def main():
    # ACM 版：读入字符串 s 与 p，输出所有异位词起始下标
    # 定长滑动窗口比较频次数组，命中时记录窗口起点
    # 时间复杂度 O(n)，空间复杂度 O(1)
    data = sys.stdin.read().split()
    s = data[0]
    p = data[1]
    m = len(p)
    if len(s) < m:
        print()
        return
    need = [0] * 26
    win = [0] * 26
    for c in p:
        need[ord(c) - 97] += 1
    res = []
    for i, c in enumerate(s):
        win[ord(c) - 97] += 1
        if i >= m:
            win[ord(s[i - m]) - 97] -= 1
        if i >= m - 1 and win == need:
            res.append(i - m + 1)
    if res:
        print(' '.join(map(str, res)))
    else:
        print()

if __name__ == "__main__":
    main()
