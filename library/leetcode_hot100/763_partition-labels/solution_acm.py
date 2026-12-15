import sys

def main():
    # 算法思路: 贪心分段。记录每个字符最后出现的位置, 扫描时扩展当前段右边界。
    # 关键点: i 到达 end 即完成一段, 输出各段长度。
    # 时间复杂度 O(n), 空间复杂度 O(1) (字符集固定为 26)。
    data = sys.stdin.read().strip().split()
    if not data:
        return
    s = data[0]
    last = {}
    for i, ch in enumerate(s):
        last[ch] = i
    ans = []
    start = end = 0
    for i, ch in enumerate(s):
        end = max(end, last[ch])
        if i == end:
            ans.append(end - start + 1)
            start = i + 1
    print(' '.join(map(str, ans)))

if __name__ == "__main__":
    main()
