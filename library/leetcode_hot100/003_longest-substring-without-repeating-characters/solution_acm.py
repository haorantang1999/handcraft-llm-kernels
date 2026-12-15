import sys

def main():
    # ACM 版：读入字符串 s，输出最长无重复子串的长度
    # 滑动窗口加哈希表记录字符最近出现位置
    # 时间复杂度 O(n)，空间复杂度 O(字符集大小)
    data = sys.stdin.read().split()
    s = data[0] if data else ""
    last = {}
    l = 0
    ans = 0
    for r, c in enumerate(s):
        if c in last:
            l = max(l, last[c] + 1)
        last[c] = r
        ans = max(ans, r - l + 1)
    print(ans)

if __name__ == "__main__":
    main()
