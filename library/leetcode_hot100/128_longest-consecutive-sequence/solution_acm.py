import sys

def main():
    # ACM 版：读入 n 与 nums，输出最长连续序列长度
    # 集合去重后仅从序列起点 x 向后扩展统计长度
    # 时间复杂度 O(n)，空间复杂度 O(n)
    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    nums = list(map(int, data[1:1 + n]))
    s = set(nums)
    best = 0
    for x in s:
        if x - 1 in s:
            continue
        cur = x
        length = 1
        while cur + 1 in s:
            cur += 1
            length += 1
        best = max(best, length)
    print(best)

if __name__ == "__main__":
    main()
